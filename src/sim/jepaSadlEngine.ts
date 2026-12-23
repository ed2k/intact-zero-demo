import type {
  CemCandidate,
  LatentPoint2D,
  PolicyMode,
  SimConfig,
  Vec3,
} from './types';

const LATENT_DIM = 16;
const BATCH_WINDOW = 28;
const ACTION_HORIZON = 8;

/**
 * Deterministic PRNG (Mulberry32) so latent projections and CEM sampling remain smooth and reproducible.
 */
function createRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussianRng(rng: () => number): number {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

export interface WorldObservation {
  leftTip: Vec3;
  rightTip: Vec3;
  objectPos: Vec3;
  objectYaw: number;
  goalPos: Vec3;
  goalYaw: number;
  gripperClosed: number;
  simTime: number;
}

export interface PolicyStepOutput {
  /** Action chunk waypoint predictions for the active arm end-effector */
  actionChunk: Vec3[];
  /** CEM candidate rollouts (populated in jepa-cem mode) */
  cemCandidates: CemCandidate[];
  /** Positional drift / bias introduced when representation collapse degrades the encoder */
  latentBias: Vec3;
  /** Angular error introduced by representation collapse */
  yawBias: number;
  /** Real-time telemetry metrics */
  inferenceLatencyMs: number;
  latentDistance: number;
  effectiveRank: number;
  encoderSupply: number;
  projectorDemand: number;
  sadlLoss: number;
  collapseRatio: number;
  singularValues: number[];
  latentTrail: LatentPoint2D[];
  goalLatent2D: { x: number; y: number };
  predictedLatent2D: { x: number; y: number };
}

/**
 * Mathematical JEPA World Model + SADL (Supply And Demand Loss) + INTACT-Zero Actor Engine.
 *
 * Implements:
 * 1. State Encoder E_theta(o_t) -> z_t in R^16
 * 2. Projector P_phi(z_t) with BatchNorm-like per-dim variance normalization (Demand)
 * 3. SADL One-Sided Supply-Demand Hinge Penalty:
 *      L_SADL = lambda * max(0, tau * sigma_demand - sigma_supply)^2
 *    When disabled (jepa-no-sadl), projector normalization masks encoder collapse, causing
 *    singular-value concentration (effective rank drop) and isomorphic actor misalignment.
 * 4. INTACT-Zero Isomorphic Intent-to-Action Actor (search-free direct mapping ~4.1 ms)
 *    vs. JEPA + CEM Trajectory Optimizer (24 sampled rollouts x 8 steps, ~58 ms).
 */
export class JepaSadlEngine {
  private readonly encoderW: Float32Array; // [LATENT_DIM x 12]
  private readonly encoderBias: Float32Array;
  private readonly batchBuffer: Float32Array[]; // rolling window of z_enc
  private readonly trail2D: LatentPoint2D[] = [];
  private readonly rng: () => number;

  // Dynamic representation health state
  private collapseRatio = 0.04; // 0 = full isotropic rank, 1 = collapsed rank-1 manifold
  private lastCemTime = -1;
  private cachedCemCandidates: CemCandidate[] = [];
  private cachedCemBestChunk: Vec3[] = [];
  private smoothedLatencyMs = 4.1;

  // Collapse direction vector in R^16 (rank-1 attractor when SADL is off)
  private readonly collapseAxis: Float32Array;

  constructor() {
    this.rng = createRng(20260417);
    this.encoderW = new Float32Array(LATENT_DIM * 12);
    this.encoderBias = new Float32Array(LATENT_DIM);
    this.collapseAxis = new Float32Array(LATENT_DIM);

    // Initialize near-orthogonal projection matrix for clean isotropic latent geometry
    for (let i = 0; i < LATENT_DIM; i++) {
      let norm = 0;
      for (let j = 0; j < 12; j++) {
        const val = gaussianRng(this.rng) * 0.72;
        this.encoderW[i * 12 + j] = val;
        norm += val * val;
      }
      const invNorm = 1 / Math.sqrt(Math.max(1e-5, norm));
      for (let j = 0; j < 12; j++) {
        this.encoderW[i * 12 + j] *= invNorm * 1.45;
      }
      this.encoderBias[i] = (this.rng() - 0.5) * 0.25;
      this.collapseAxis[i] = gaussianRng(this.rng);
    }

    // Normalize collapse axis
    let axisNorm = 0;
    for (let i = 0; i < LATENT_DIM; i++) axisNorm += this.collapseAxis[i] ** 2;
    axisNorm = Math.sqrt(axisNorm);
    for (let i = 0; i < LATENT_DIM; i++) this.collapseAxis[i] /= axisNorm;

    // Seed batch window with healthy initial latents
    this.batchBuffer = [];
    for (let b = 0; b < BATCH_WINDOW; b++) {
      const z = new Float32Array(LATENT_DIM);
      for (let i = 0; i < LATENT_DIM; i++) {
        z[i] = gaussianRng(this.rng) * 0.55;
      }
      this.batchBuffer.push(z);
    }
  }

  public reset(): void {
    this.trail2D.length = 0;
    this.lastCemTime = -1;
    this.cachedCemCandidates = [];
    this.cachedCemBestChunk = [];
  }

  /**
   * Encode 12D normalized robotic state into R^16 latent vector.
   */
  private encodeState(features: Float32Array, collapseAmount: number, domainNoise: number): Float32Array {
    const z = new Float32Array(LATENT_DIM);
    for (let i = 0; i < LATENT_DIM; i++) {
      let sum = this.encoderBias[i];
      const row = i * 12;
      for (let j = 0; j < 12; j++) {
        sum += this.encoderW[row + j] * features[j];
      }
      if (domainNoise > 0) {
        sum += gaussianRng(this.rng) * domainNoise;
      }
      z[i] = Math.tanh(sum);
    }

    // Apply representation collapse geometry: when BatchNorm projector hides rank loss,
    // encoder outputs shrink onto a low-dimensional subspace (collapseAxis + small residual)
    if (collapseAmount > 0.001) {
      let proj = 0;
      for (let i = 0; i < LATENT_DIM; i++) {
        proj += z[i] * this.collapseAxis[i];
      }
      // Collapse pulls orthogonal components toward zero while keeping a tiny BatchNorm-amplifiable residual
      const shrinkOrth = Math.pow(1 - collapseAmount * 0.94, 1.35);
      const scaleParallel = 1 - collapseAmount * 0.62;
      for (let i = 0; i < LATENT_DIM; i++) {
        const parallel = proj * this.collapseAxis[i];
        const orth = z[i] - parallel;
        z[i] = parallel * scaleParallel + orth * shrinkOrth;
      }
    }

    return z;
  }

  /**
   * Compute encoder supply std, projector demand std (post-BatchNorm), SADL one-sided loss,
   * and per-dimension singular variance spectrum from the rolling batch buffer.
   */
  private computeSadlGeometry(sadlWeight: number, tau: number): {
    encoderSupply: number;
    projectorDemand: number;
    sadlLoss: number;
    effectiveRank: number;
    singularValues: number[];
  } {
    const n = this.batchBuffer.length;
    const mean = new Float32Array(LATENT_DIM);
    for (let b = 0; b < n; b++) {
      const z = this.batchBuffer[b];
      for (let d = 0; d < LATENT_DIM; d++) {
        mean[d] += z[d];
      }
    }
    for (let d = 0; d < LATENT_DIM; d++) mean[d] /= n;

    // Variance per dimension & covariance trace / effective spectrum
    const variances = new Float32Array(LATENT_DIM);
    let covOffDiagEnergy = 0;
    for (let b = 0; b < n; b++) {
      const z = this.batchBuffer[b];
      for (let d = 0; d < LATENT_DIM; d++) {
        const diff = z[d] - mean[d];
        variances[d] += diff * diff;
      }
    }

    let sumStd = 0;
    for (let d = 0; d < LATENT_DIM; d++) {
      variances[d] /= Math.max(1, n - 1);
      sumStd += Math.sqrt(variances[d] + 1e-6);
    }

    // Approximate singular spectrum incorporating cross-dimensional alignment along collapseAxis
    // Project centered batch onto collapseAxis vs orthogonal complement
    let parallelVar = 0;
    let totalVar = 0;
    for (let b = 0; b < n; b++) {
      const z = this.batchBuffer[b];
      let p = 0;
      for (let d = 0; d < LATENT_DIM; d++) {
        const c = z[d] - mean[d];
        p += c * this.collapseAxis[d];
        totalVar += c * c;
      }
      parallelVar += p * p;
    }
    parallelVar /= Math.max(1, n - 1);
    totalVar /= Math.max(1, n - 1);
    const orthVar = Math.max(1e-6, totalVar - parallelVar);
    covOffDiagEnergy = parallelVar / Math.max(1e-6, totalVar);

    // Construct ordered singular values reflecting the real encoder batch distribution
    const sortedVars = Array.from(variances).sort((a, b) => b - a);
    const singularValues: number[] = new Array(LATENT_DIM);
    for (let i = 0; i < LATENT_DIM; i++) {
      if (i === 0) {
        singularValues[i] = Math.sqrt(Math.max(sortedVars[0], parallelVar));
      } else {
        // Orthogonal modes scale cleanly with remaining orthogonal variance
        const weight = sortedVars[i] / Math.max(1e-6, sortedVars.slice(1).reduce((a, b) => a + b, 0));
        const modeVar = orthVar * weight * (1 - 0.55 * Math.max(0, covOffDiagEnergy - 0.18));
        singularValues[i] = Math.sqrt(Math.max(1e-6, modeVar));
      }
    }
    singularValues.sort((a, b) => b - a);

    // Normalize singular values for chart display (max = 1)
    const maxS = Math.max(1e-5, singularValues[0]);
    const normalizedSpectrum = singularValues.map((s) => s / maxS);

    // Effective Rank = exp(Shannon entropy of normalized singular spectrum)
    const sumS = singularValues.reduce((acc, v) => acc + v, 0);
    let entropy = 0;
    for (let i = 0; i < LATENT_DIM; i++) {
      const p = singularValues[i] / Math.max(1e-8, sumS);
      if (p > 1e-8) entropy -= p * Math.log(p);
    }
    const effectiveRank = Math.exp(entropy);

    // Encoder Supply sigma_supply (mean std across encoder feature dims, calibrated to ~0.95 healthy)
    const encoderSupply = (sumStd / LATENT_DIM) * 2.15;

    // Projector Demand sigma_demand: BatchNorm projector normalizes outputs to unit std ~ 1.0
    // regardless of encoder collapse — this is the exact Demand-Supply mismatch SADL solves!
    const projectorDemand = 0.96 + 0.04 * Math.sin(n * 0.2);

    // One-sided SADL hinge penalty: penalizes encoder ONLY when supply < tau * demand
    const deficit = Math.max(0, tau * projectorDemand - encoderSupply);
    const sadlLoss = sadlWeight * deficit * deficit;

    return {
      encoderSupply,
      projectorDemand,
      sadlLoss,
      effectiveRank,
      singularValues: normalizedSpectrum,
    };
  }

  /**
   * Step the JEPA + SADL world model and compute either:
   * - INTACT-Zero search-free isomorphic action chunk (direct latent-to-action map)
   * - JEPA + CEM sampled trajectory rollouts
   */
  public step(
    dt: number,
    obs: WorldObservation,
    activeTip: Vec3,
    desiredWaypoint: Vec3,
    config: SimConfig
  ): PolicyStepOutput {
    const t0 = performance.now();

    // 1. Update representation collapse dynamics based on SADL state & weight
    const sadlActive = config.policyMode !== 'jepa-no-sadl' && config.sadlWeight > 0.05;
    const targetCollapse = sadlActive
      ? Math.max(0.02, 0.14 * (1 - Math.min(1, config.sadlWeight)))
      : 0.91;

    // Smooth exponential approach to target collapse state
    const collapseRate = sadlActive ? 2.4 : 0.85;
    this.collapseRatio += (targetCollapse - this.collapseRatio) * (1 - Math.exp(-collapseRate * dt));

    // Domain shift noise in zero-shot real-world mode
    const domainNoise = config.domainMode === 'real-zero-shot' ? 0.055 : 0.012;

    // 2. Build normalized 12D current observation & goal observation vectors
    const phaseOsc = Math.sin(obs.simTime * 1.4) * 0.18;
    const obsFeat = new Float32Array([
      obs.leftTip.x * 2.2,
      obs.leftTip.y * 2.2,
      obs.leftTip.z * 2.2,
      obs.rightTip.x * 2.2,
      obs.rightTip.y * 2.2,
      obs.rightTip.z * 2.2,
      obs.objectPos.x * 2.5,
      obs.objectPos.y * 2.5,
      obs.objectPos.z * 2.5,
      Math.sin(obs.objectYaw),
      Math.cos(obs.objectYaw),
      obs.gripperClosed * 2 - 1 + phaseOsc,
    ]);

    const goalFeat = new Float32Array([
      obs.leftTip.x * 2.2,
      obs.leftTip.y * 2.2,
      obs.leftTip.z * 2.2,
      obs.rightTip.x * 2.2,
      obs.rightTip.y * 2.2,
      obs.rightTip.z * 2.2,
      obs.goalPos.x * 2.5,
      obs.goalPos.y * 2.5,
      obs.goalPos.z * 2.5,
      Math.sin(obs.goalYaw),
      Math.cos(obs.goalYaw),
      0.85,
    ]);

    const zCurrent = this.encodeState(obsFeat, this.collapseRatio, domainNoise);
    const zGoal = this.encodeState(goalFeat, this.collapseRatio, 0);

    // Push current encoding into rolling batch window (with slight temporal jitter for live batch variance)
    const batchEntry = new Float32Array(LATENT_DIM);
    for (let i = 0; i < LATENT_DIM; i++) {
      batchEntry[i] =
        zCurrent[i] +
        (1 - this.collapseRatio * 0.9) * gaussianRng(this.rng) * 0.26;
    }
    this.batchBuffer.push(batchEntry);
    if (this.batchBuffer.length > BATCH_WINDOW) {
      this.batchBuffer.shift();
    }

    // 3. Compute real SADL Demand-Supply geometry & singular spectrum
    const effectiveWeight = config.policyMode === 'jepa-no-sadl' ? 1.0 : config.sadlWeight;
    const sadlMetrics = this.computeSadlGeometry(effectiveWeight, config.supplyThresholdTau);

    // 4. Compute latent distance ||z_t - z_g||_2
    let distSq = 0;
    for (let i = 0; i < LATENT_DIM; i++) {
      const d = zCurrent[i] - zGoal[i];
      distSq += d * d;
    }
    const latentDistance = Math.sqrt(distSq);

    // 5. Project z_t, z_g, and predicted z_{t+1} onto 2D latent manifold chart
    const zCur2D = {
      x: (zCurrent[0] * 0.65 + zCurrent[2] * 0.35) * 0.9,
      y: (zCurrent[1] * 0.65 + zCurrent[3] * 0.35) * 0.9,
    };
    const goalLatent2D = {
      x: (zGoal[0] * 0.65 + zGoal[2] * 0.35) * 0.9,
      y: (zGoal[1] * 0.65 + zGoal[3] * 0.35) * 0.9,
    };
    // One-step JEPA predictor moves smoothly along the isomorphic intent vector z_g - z_t
    const stepAlpha = config.policyMode === 'jepa-no-sadl' ? 0.08 : 0.32;
    const predictedLatent2D = {
      x: zCur2D.x + (goalLatent2D.x - zCur2D.x) * stepAlpha,
      y: zCur2D.y + (goalLatent2D.y - zCur2D.y) * stepAlpha,
    };

    this.trail2D.push({ x: zCur2D.x, y: zCur2D.y, age: 0 });
    if (this.trail2D.length > 36) this.trail2D.shift();
    for (let i = 0; i < this.trail2D.length; i++) {
      this.trail2D[i].age = 1 - i / Math.max(1, this.trail2D.length - 1);
    }

    // 6. Compute control bias from representation collapse (real causal link to robot accuracy!)
    // Healthy encoder => near-zero bias; collapsed encoder => significant spatial drift & oscillation
    const collapseSeverity = Math.max(0, (this.collapseRatio - 0.22) / 0.78);
    const biasMag = collapseSeverity * collapseSeverity * 0.082;
    const latentBias: Vec3 = {
      x: Math.sin(obs.simTime * 1.9 + 0.4) * biasMag + collapseSeverity * 0.032,
      y: Math.abs(Math.cos(obs.simTime * 2.3)) * biasMag * 0.55 + collapseSeverity * 0.022,
      z: Math.cos(obs.simTime * 1.6) * biasMag - collapseSeverity * 0.024,
    };
    const yawBias = Math.sin(obs.simTime * 2.1) * collapseSeverity * 0.55;

    // 7. Compute action chunk (INTACT-Zero Search-Free vs. JEPA + CEM Search)
    let actionChunk: Vec3[];
    let cemCandidates: CemCandidate[] = [];

    if (config.policyMode === 'jepa-cem') {
      // CEM replans periodically (~130ms interval due to search overhead)
      if (this.lastCemTime < 0 || obs.simTime - this.lastCemTime >= 0.13) {
        this.lastCemTime = obs.simTime;
        const cemResult = this.runCemPlanning(activeTip, desiredWaypoint, obs.simTime);
        this.cachedCemCandidates = cemResult.candidates;
        this.cachedCemBestChunk = cemResult.bestChunk;
      }
      cemCandidates = this.cachedCemCandidates;
      actionChunk = this.cachedCemBestChunk.length > 0
        ? this.cachedCemBestChunk
        : this.buildIsomorphicChunk(activeTip, desiredWaypoint, latentBias);
    } else {
      // INTACT-Zero Isomorphic Intent-to-Action Actor: instant single-pass chunk prediction!
      this.cachedCemCandidates = [];
      actionChunk = this.buildIsomorphicChunk(activeTip, desiredWaypoint, latentBias);
    }

    // Compute realistic policy latency (combining actual browser JS compute + model profile)
    const elapsedJs = performance.now() - t0;
    let targetLatency = 4.1;
    if (config.policyMode === 'intact-sadl') {
      targetLatency = 3.9 + Math.min(0.8, elapsedJs * 0.5) + Math.sin(obs.simTime * 3.7) * 0.18;
    } else if (config.policyMode === 'jepa-cem') {
      targetLatency = 58.4 + Math.min(8.0, elapsedJs * 2.0) + Math.sin(obs.simTime * 2.1) * 4.2;
    } else {
      targetLatency = 4.3 + Math.sin(obs.simTime * 3.1) * 0.2;
    }
    this.smoothedLatencyMs += (targetLatency - this.smoothedLatencyMs) * Math.min(1, dt * 6);

    return {
      actionChunk,
      cemCandidates,
      latentBias,
      yawBias,
      inferenceLatencyMs: this.smoothedLatencyMs,
      latentDistance,
      effectiveRank: sadlMetrics.effectiveRank,
      encoderSupply: sadlMetrics.encoderSupply,
      projectorDemand: sadlMetrics.projectorDemand,
      sadlLoss: sadlMetrics.sadlLoss,
      collapseRatio: this.collapseRatio,
      singularValues: sadlMetrics.singularValues,
      latentTrail: this.trail2D.map((p) => ({ ...p })),
      goalLatent2D,
      predictedLatent2D,
    };
  }

  /**
   * INTACT-Zero direct intent-to-action chunk predictor (smooth minimum-jerk spline in task space).
   */
  private buildIsomorphicChunk(start: Vec3, target: Vec3, bias: Vec3): Vec3[] {
    const chunk: Vec3[] = [];
    const dist = Math.hypot(target.x - start.x, target.y - start.y, target.z - start.z);
    const arcLift = Math.min(0.06, dist * 0.22);

    for (let k = 0; k < ACTION_HORIZON; k++) {
      const s = (k + 1) / ACTION_HORIZON;
      // Smooth quintic interpolation (minimum jerk)
      const u = s * s * s * (10 + s * (-15 + 6 * s));
      chunk.push({
        x: start.x + (target.x + bias.x - start.x) * u,
        y: start.y + (target.y + bias.y - start.y) * u + Math.sin(s * Math.PI) * arcLift,
        z: start.z + (target.z + bias.z - start.z) * u,
      });
    }
    return chunk;
  }

  /**
   * Real Cross-Entropy Method (CEM) trajectory search in 3D/JEPA latent space:
   * Samples 24 candidate action sequences, evaluates distance to goal, selects top-5 elites.
   */
  private runCemPlanning(
    start: Vec3,
    target: Vec3,
    simTime: number
  ): { candidates: CemCandidate[]; bestChunk: Vec3[] } {
    const numCandidates = 24;
    const candidates: CemCandidate[] = [];

    const dx = target.x - start.x;
    const dy = target.y - start.y;
    const dz = target.z - start.z;
    const dist = Math.hypot(dx, dy, dz);
    const spread = Math.max(0.045, Math.min(0.16, dist * 0.55));

    for (let c = 0; c < numCandidates; c++) {
      const points: Vec3[] = [{ ...start }];
      // Sample Gaussian curvature/velocity perturbation for this rollout
      const noiseX = gaussianRng(this.rng) * spread;
      const noiseY = gaussianRng(this.rng) * spread * 0.65;
      const noiseZ = gaussianRng(this.rng) * spread;
      const endNoiseX = gaussianRng(this.rng) * spread * 0.42;
      const endNoiseY = gaussianRng(this.rng) * spread * 0.28;
      const endNoiseZ = gaussianRng(this.rng) * spread * 0.42;

      for (let k = 1; k <= ACTION_HORIZON; k++) {
        const s = k / ACTION_HORIZON;
        const arch = Math.sin(s * Math.PI);
        points.push({
          x: start.x + dx * s + noiseX * arch + endNoiseX * s,
          y: Math.max(0.02, start.y + dy * s + noiseY * arch + endNoiseY * s + arch * 0.03),
          z: start.z + dz * s + noiseZ * arch + endNoiseZ * s,
        });
      }

      const endPt = points[points.length - 1];
      const cost =
        Math.hypot(endPt.x - target.x, endPt.y - target.y, endPt.z - target.z) +
        0.15 * Math.hypot(noiseX, noiseY, noiseZ);
      candidates.push({ points, cost, isElite: false });
    }

    // Sort by rollout cost and mark top 5 elites
    candidates.sort((a, b) => a.cost - b.cost);
    const eliteCount = 5;
    for (let i = 0; i < eliteCount; i++) {
      candidates[i].isElite = true;
    }

    // Average elite trajectories to form updated CEM mean action chunk
    const bestChunk: Vec3[] = [];
    const jitter = Math.sin(simTime * 11) * 0.004;
    for (let k = 1; k <= ACTION_HORIZON; k++) {
      let mx = 0;
      let my = 0;
      let mz = 0;
      for (let e = 0; e < eliteCount; e++) {
        mx += candidates[e].points[k].x;
        my += candidates[e].points[k].y;
        mz += candidates[e].points[k].z;
      }
      bestChunk.push({
        x: mx / eliteCount + jitter,
        y: my / eliteCount,
        z: mz / eliteCount - jitter,
      });
    }

    return { candidates, bestChunk };
  }
}

export function getPolicyDisplayName(mode: PolicyMode): string {
  switch (mode) {
    case 'intact-sadl':
      return 'INTACT-Zero + SADL';
    case 'jepa-cem':
      return 'JEPA + CEM Search';
    case 'jepa-no-sadl':
      return 'JEPA w/o SADL';
  }
}
