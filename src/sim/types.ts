export type PolicyMode = 'intact-sadl' | 'jepa-cem' | 'jepa-no-sadl';

export type TaskId = 'block-stack' | 'marker-insert' | 'bimanual-cube';

export type DomainMode = 'sim' | 'real-zero-shot';

export type CameraPreset = 'overview' | 'front-bench' | 'closeup' | 'overhead';

export type ArmSide = 'left' | 'right';

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

export interface JointAngles {
  j1: number; // Base yaw
  j2: number; // Shoulder pitch
  j3: number; // Elbow pitch
  j4: number; // Forearm roll
  j5: number; // Wrist pitch
  j6: number; // Wrist roll
  gripper: number; // 0 = closed, 1 = open
}

export interface CemCandidate {
  points: Vec3[];
  cost: number;
  isElite: boolean;
}

export interface LatentPoint2D {
  x: number;
  y: number;
  age: number; // 0 = newest, 1 = oldest
}

export interface SimTelemetry {
  policyMode: PolicyMode;
  taskId: TaskId;
  domainMode: DomainMode;
  phaseLabel: string;
  cycleCount: number;
  successCount: number;
  attemptCount: number;
  inferenceLatencyMs: number;
  latentDistance: number;
  effectiveRank: number;
  maxRank: number;
  encoderSupply: number;
  projectorDemand: number;
  sadlLoss: number;
  collapseRatio: number; // 0 = healthy isotropic, 1 = collapsed
  singularValues: number[]; // 16 normalized singular values
  latentTrail: LatentPoint2D[]; // rolling projected z_t points
  goalLatent2D: { x: number; y: number };
  predictedLatent2D: { x: number; y: number };
  disturbanceActive: boolean;
}

export interface SimConfig {
  policyMode: PolicyMode;
  taskId: TaskId;
  domainMode: DomainMode;
  paused: boolean;
  simSpeed: number; // 0.5 - 2.0
  sadlWeight: number; // 0.0 - 2.0
  supplyThresholdTau: number; // 0.5 - 1.2
  showActionChunk: boolean;
  showGoalGhost: boolean;
  showCameraFrustum: boolean;
  showCameraFeeds: boolean;
}
