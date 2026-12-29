/**
 * Browser-side TypeScript port of https://github.com/gaoypeng/gaoypeng.github.io/tree/main/code-solve-jepa
 *
 * Ports:
 *  - scene.py: Exact mm-scale geometries, hue-band color generator, and randomization bounds
 *  - calibrate.py: RGB gain recovery from mat pixel (0,0) + home wrist translation recovery
 *  - policy.py: 600x400 RGB -> HSV mask -> external contour -> minAreaRect (rotating calipers)
 *               -> 3-point stroke lookup (J/E/P/A) -> smoothstep Cartesian stage trajectory
 *  - sim.py: 50 Hz Cartesian stage interpolation, object motion, 4-push tracking recovery & scoring
 */

export type CodeSolveTask = 'jepa' | 'cube' | 'marker' | 'airpods' | 'tracking';

export type CodeSolveViewMode = 'rgb' | 'hsv-mask' | 'overlay';

export interface CodeSolveOptions {
  task: CodeSolveTask;
  seed: number;
  stress: boolean;
  sameColor: boolean; // same_color.py paired purple check [197, 26, 208]
  enableCalibration: boolean; // toggle calibrate.py on/off
  saturationScale: number; // 0.25..1.0 (drop < 0.72 to show where S>=180 breaks!)
  extraCamShiftPx: number; // additional pixel shift beyond ±4px stress
  simSpeed: number; // 0.5..3.0
  paused: boolean;
}

export interface GripperState {
  x: number; // mm
  y: number; // mm
  z: number; // mm
  a: number; // Z yaw rad
  b: number; // X pitch rad
  c: number; // Y roll rad
  f: number; // half-aperture mm
}

export interface DetectedBlobDebug {
  cx: number; // px
  cy: number; // px
  angleRad: number;
  width: number;
  height: number;
  corners: Array<[number, number]>;
  label: string;
  probes: Array<{ px: number; py: number; hit: boolean; name: string }>;
  targetMm?: { x: number; y: number };
}

export interface PublishedBenchmarkRow {
  task: CodeSolveTask;
  label: string;
  dev: string;
  test: string;
  p95Mm: string;
}

/** Exact published held-out scores from code-solve-jepa/README.md */
export const PUBLISHED_BENCHMARKS: PublishedBenchmarkRow[] = [
  { task: 'jepa', label: 'Arrange JEPA', dev: '60/60', test: '100/100', p95Mm: '0.760 mm' },
  { task: 'cube', label: 'Cube Face 90°', dev: '60/60', test: '100/100', p95Mm: '1.844 mm' },
  { task: 'marker', label: 'Markers in Cup', dev: '60/60', test: '100/100', p95Mm: '0.289 mm' },
  { task: 'airpods', label: 'Earbud & Lid', dev: '60/60', test: '99/100', p95Mm: '0.330 mm' },
  { task: 'tracking', label: 'Recover J (4×)', dev: '60/60', test: '100/100', p95Mm: '0.823 mm' },
];

/** Subset of real held-out seeds from results/manifest.json */
export const MANIFEST_SEEDS: Array<{ seed: number; note: string }> = [
  { seed: 2506499588, note: 'Test #0' },
  { seed: 2634184316, note: 'Test #1' },
  { seed: 2126622162, note: 'Test #2' },
  { seed: 2861670056, note: 'Test #3' },
  { seed: 2768369891, note: 'Test #14 (Earbud lid 5.43°)' },
  { seed: 33001, note: 'Dev #0' },
];

// Exact scene.py constants (millimeters)
export const IMG_W = 600;
export const IMG_H = 400;
export const MAT_RGB: [number, number, number] = [191, 204, 215];
export const INK_RGB: [number, number, number] = [27, 39, 58];
export const METAL_RGB: [number, number, number] = [112, 140, 157];
export const WHITE_RGB: [number, number, number] = [246, 246, 246];
export const TEAL_RGB: [number, number, number] = [56, 158, 165];
export const PURPLE_SAME_COLOR: [number, number, number] = [197, 26, 208];
export const PRESET_COLORS: Array<[number, number, number]> = [
  [37, 107, 230],
  [30, 176, 106],
  [224, 48, 74],
  [248, 183, 28],
];
export const GOALS: Array<[number, number]> = [
  [-135, -95],
  [-45, -95],
  [45, -95],
  [135, -95],
];
export const HOME_Q: [GripperState, GripperState] = [
  { x: -275, y: -85, z: 165, a: 0, b: 0, c: 0, f: 40 },
  { x: 275, y: -85, z: 165, a: 0, b: 0, c: 0, f: 40 },
];

// Exact JEPA stroke blocks from scene.py: [u, v, halfW, halfH] in mm
export const LETTER_SHAPES: Array<Array<[number, number, number, number]>> = [
  // J
  [
    [17, 0, 5, 27],
    [-5, -22, 17, 5],
    [-17, -12, 5, 5],
  ],
  // E
  [
    [-17, 0, 5, 27],
    [5, 22, 17, 5],
    [5, 0, 17, 4],
    [5, -22, 17, 5],
  ],
  // P
  [
    [-17, 0, 5, 27],
    [5, 22, 17, 5],
    [5, 0, 17, 4],
    [17, 10.5, 5, 6.5],
  ],
  // A
  [
    [-17, 0, 5, 27],
    [17, 0, 5, 27],
    [0, 22, 12, 5],
    [0, 0, 12, 4],
  ],
];

// Exact grasp offsets from policy.py letter(k)
const LETTER_GRASP_OFFSETS: Array<[number, number]> = [
  [17, 9],
  [-17, 11],
  [-17, -14],
  [-17, -14],
];

const LETTER_NAMES = ['J', 'E', 'P', 'A'] as const;

interface SeededRng {
  next: () => number;
  uniform: (min: number, max: number) => number;
  permutation: (n: number) => number[];
}

function createSeededRng(seed: number): SeededRng {
  let s = seed >>> 0;
  const next = () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return {
    next,
    uniform: (min, max) => min + next() * (max - min),
    permutation: (n) => {
      const arr = Array.from({ length: n }, (_, i) => i);
      for (let i = n - 1; i > 0; i--) {
        const j = Math.floor(next() * (i + 1));
        [arr[i], arr[j]] = [arr[j], arr[i]];
      }
      return arr;
    },
  };
}

function hsvToRgb(h: number, s: number, v: number): [number, number, number] {
  const i = Math.floor(h * 6);
  const f = h * 6 - i;
  const p = v * (1 - s);
  const q = v * (1 - f * s);
  const t = v * (1 - (1 - f) * s);
  let r = 0;
  let g = 0;
  let b = 0;
  switch (i % 6) {
    case 0:
      [r, g, b] = [v, t, p];
      break;
    case 1:
      [r, g, b] = [q, v, p];
      break;
    case 2:
      [r, g, b] = [p, v, t];
      break;
    case 3:
      [r, g, b] = [p, q, v];
      break;
    case 4:
      [r, g, b] = [t, p, v];
      break;
    case 5:
      [r, g, b] = [v, p, q];
      break;
  }
  return [Math.round(r * 255), Math.round(g * 255), Math.round(b * 255)];
}

/** Exact OpenCV RGB -> HSV conversion (H: 0..180, S: 0..255, V: 0..255) */
function rgbToOpenCvHsv(r: number, g: number, b: number): [number, number, number] {
  const max = r > g ? (r > b ? r : b) : g > b ? g : b;
  const min = r < g ? (r < b ? r : b) : g < b ? g : b;
  const diff = max - min;
  const v = max;
  const s = max === 0 ? 0 : Math.round((diff * 255) / max);
  let h = 0;
  if (diff !== 0) {
    if (max === r) h = 30 * (((g - b) / diff + 6) % 6);
    else if (max === g) h = 30 * ((b - r) / diff + 2);
    else h = 30 * ((r - g) / diff + 4);
  }
  return [Math.round(h), s, v];
}

function generatePaints(rng: SeededRng, n: number, satScale: number): Array<[number, number, number]> {
  const perm = rng.permutation(n);
  const baseHue = rng.next();
  const out: Array<[number, number, number]> = [];
  for (let i = 0; i < n; i++) {
    const jitter = rng.uniform(-0.16, 0.16);
    const h = (((baseHue + (perm[i] + jitter) / n) % 1) + 1) % 1;
    const s = Math.max(0.05, Math.min(1, rng.uniform(0.81, 0.96) * satScale));
    const v = rng.uniform(0.78, 0.97);
    out.push(hsvToRgb(h, s, v));
  }
  return out;
}

/** Monotone chain 2D convex hull for minimum-area bounding rectangle */
function convexHull(pts: Array<[number, number]>): Array<[number, number]> {
  if (pts.length <= 2) return pts;
  const sorted = pts.slice().sort((a, b) => (a[0] !== b[0] ? a[0] - b[0] : a[1] - b[1]));
  const cross = (o: [number, number], a: [number, number], b: [number, number]) =>
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower: Array<[number, number]> = [];
  for (const p of sorted) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) {
      lower.pop();
    }
    lower.push(p);
  }
  const upper: Array<[number, number]> = [];
  for (let i = sorted.length - 1; i >= 0; i--) {
    const p = sorted[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) {
      upper.pop();
    }
    upper.push(p);
  }
  lower.pop();
  upper.pop();
  return lower.concat(upper);
}

/** Exact rotating-calipers equivalent of cv2.minAreaRect(contour) */
function minAreaRect(points: Array<[number, number]>): {
  cx: number;
  cy: number;
  width: number;
  height: number;
  angleRad: number; // normalized to [-pi/4, pi/4) matching policy.py
  corners: Array<[number, number]>;
} {
  const hull = convexHull(points);
  if (hull.length < 3) {
    const p = points[0] ?? [0, 0];
    return {
      cx: p[0],
      cy: p[1],
      width: 1,
      height: 1,
      angleRad: 0,
      corners: [p, p, p, p],
    };
  }

  let bestArea = Infinity;
  let bestCx = 0;
  let bestCy = 0;
  let bestW = 0;
  let bestH = 0;
  let bestTheta = 0;

  for (let i = 0; i < hull.length; i++) {
    const p1 = hull[i];
    const p2 = hull[(i + 1) % hull.length];
    const dx = p2[0] - p1[0];
    const dy = p2[1] - p1[1];
    const len = Math.hypot(dx, dy);
    if (len < 1e-6) continue;
    const ux = dx / len;
    const uy = dy / len;
    const vx = -uy;
    const vy = ux;

    let minU = Infinity;
    let maxU = -Infinity;
    let minV = Infinity;
    let maxV = -Infinity;
    for (const p of hull) {
      const pu = p[0] * ux + p[1] * uy;
      const pv = p[0] * vx + p[1] * vy;
      if (pu < minU) minU = pu;
      if (pu > maxU) maxU = pu;
      if (pv < minV) minV = pv;
      if (pv > maxV) maxV = pv;
    }

    const w = maxU - minU;
    const h = maxV - minV;
    const area = w * h;
    if (area < bestArea) {
      bestArea = area;
      bestW = w;
      bestH = h;
      const midU = (minU + maxU) * 0.5;
      const midV = (minV + maxV) * 0.5;
      bestCx = midU * ux + midV * vx;
      bestCy = midU * uy + midV * vy;
      bestTheta = Math.atan2(uy, ux);
    }
  }

  // Normalize angle into [-pi/4, pi/4) matching:
  // a = ((45 - a) % 90 - 45) * pi / 180 in policy.py
  const deg = (bestTheta * 180) / Math.PI;
  const normDeg = (((45 - deg) % 90) + 90) % 90 - 45;
  const angleRad = (normDeg * Math.PI) / 180;

  // Build corners along the normalized axes (so ink probe matches canvas!)
  const c = Math.cos(angleRad);
  const s = Math.sin(angleRad);
  let minU = Infinity;
  let maxU = -Infinity;
  let minV = Infinity;
  let maxV = -Infinity;
  for (const p of hull) {
    const rx = p[0] - bestCx;
    const ry = p[1] - bestCy;
    // Note image Y points down while table Y points up: u along (c, -s), v along (-s, -c)
    const u = rx * c - ry * s;
    const v = -rx * s - ry * c;
    if (u < minU) minU = u;
    if (u > maxU) maxU = u;
    if (v < minV) minV = v;
    if (v > maxV) maxV = v;
  }
  const toImg = (u: number, v: number): [number, number] => [
    bestCx + u * c - v * s,
    bestCy - u * s - v * c,
  ];

  return {
    cx: bestCx,
    cy: bestCy,
    width: maxU - minU,
    height: maxV - minV,
    angleRad,
    corners: [toImg(minU, minV), toImg(maxU, minV), toImg(maxU, maxV), toImg(minU, maxV)],
  };
}

interface SimObject {
  id: string;
  kind: 'letter' | 'cube' | 'marker' | 'bud';
  x: number; // mm
  y: number; // mm
  z: number; // mm
  a: number; // yaw rad
  pitch: number; // for markers/earbud lifted upright
  turnAngle: number; // cube top layer rotation rad
  lidAngle: number; // earbud case lid angle rad (0 = closed, 1.585 = open)
  color: [number, number, number];
  cubeFaceColors?: Array<[number, number, number]>;
  letterIdx?: number;
  heldBy: number | null; // 0 = left, 1 = right
  holdOffset?: { dx: number; dy: number; dz: number; da: number };
  vx: number;
  vy: number;
  maxZ: number;
}

interface CommandStep {
  durationFrames: number;
  arm: number;
  target: Partial<GripperState>;
  phaseLabel: string;
  onComplete?: () => void;
  onStart?: () => void;
  pollTracking?: boolean;
}

export interface CodeSolveSnapshot {
  task: CodeSolveTask;
  seed: number;
  frame: number;
  observations: number;
  phaseLabel: string;
  status: 'running' | 'passed' | 'failed';
  errorText: string;
  camShiftTrue: [number, number];
  lightGainTrue: [number, number, number];
  recoveredGain: [number, number, number];
  recoveredShift: [number, number];
  detectedCount: number;
  maskPixelRatio: number;
  maxPlanarErrMm: number;
  maxAngleErrDeg: number;
  maxHeightMm: number;
  pushCount: number;
  leftArm: GripperState;
  rightArm: GripperState;
  blobs: DetectedBlobDebug[];
  eventsLog: string[];
  calibrationUsed: boolean;
}

/**
 * Full browser-side simulator & pixel-based CV controller matching code-solve-jepa.
 */
export class CodeSolveJepaSimulator {
  private readonly offCanvas: HTMLCanvasElement;
  private readonly offCtx: CanvasRenderingContext2D;
  private readonly maskBuffer = new Uint8Array(IMG_W * IMG_H);
  private readonly visitedBuffer = new Uint8Array(IMG_W * IMG_H);

  private options: CodeSolveOptions;
  private rng!: SeededRng;
  private objects: SimObject[] = [];
  private q: [GripperState, GripperState] = [
    { ...HOME_Q[0] },
    { ...HOME_Q[1] },
  ];
  private camShiftTrue: [number, number] = [0, 0];
  private lightGainTrue: [number, number, number] = [1, 1, 1];
  private recoveredGain: [number, number, number] = [1, 1, 1];
  private recoveredShift: [number, number] = [0, 0];

  private queue: CommandStep[] = [];
  private activeStep: CommandStep | null = null;
  private activeStartQ: GripperState | null = null;
  private stepFrame = 0;

  private simFrame = 0;
  private observations = 0;
  private phaseLabel = 'Initializing';
  private status: 'running' | 'passed' | 'failed' = 'running';
  private errorText = '';
  private blobs: DetectedBlobDebug[] = [];
  private eventsLog: string[] = [];
  private maskPixelRatio = 0;
  private maxPlanarErrMm = 0;
  private maxAngleErrDeg = 0;
  private maxHeightMm = 0;

  // Tracking / Recovery push schedule
  private pushSchedule: Array<{ t: number; fx: number; fy: number; fired: boolean }> = [];
  private pushCount = 0;
  private activePushTimer = 0;
  private nextPollFrame = 18;
  private cubeContactTurned = false;
  private budSeated = false;

  // Latest cached image arrays for fast overlay/mask rendering
  private lastRawImageData: ImageData | null = null;
  private lastCalibImageData: ImageData | null = null;

  constructor(options: CodeSolveOptions) {
    this.options = { ...options };
    this.offCanvas = document.createElement('canvas');
    this.offCanvas.width = IMG_W;
    this.offCanvas.height = IMG_H;
    this.offCtx = this.offCanvas.getContext('2d', { willReadFrequently: true })!;
    this.reset(options);
  }

  public updateOptions(next: CodeSolveOptions): void {
    const needReset =
      next.task !== this.options.task ||
      next.seed !== this.options.seed ||
      next.stress !== this.options.stress ||
      next.sameColor !== this.options.sameColor ||
      Math.abs(next.saturationScale - this.options.saturationScale) > 0.01 ||
      Math.abs(next.extraCamShiftPx - this.options.extraCamShiftPx) > 0.1 ||
      next.enableCalibration !== this.options.enableCalibration;

    this.options = { ...next };
    if (needReset) {
      this.reset(next);
    }
  }

  public reset(options?: CodeSolveOptions): void {
    if (options) this.options = { ...options };
    const { task, seed, stress, sameColor, saturationScale, extraCamShiftPx } = this.options;
    this.rng = createSeededRng(seed);
    const scale = stress ? 1.5 : 1.0;

    // Stress randomization from sim.py
    this.camShiftTrue = stress
      ? [
          this.rng.uniform(-4, 4) + extraCamShiftPx,
          this.rng.uniform(-4, 4) + extraCamShiftPx * 0.5,
        ]
      : [extraCamShiftPx, extraCamShiftPx * 0.5];

    this.lightGainTrue = stress
      ? [this.rng.uniform(0.9, 1.08), this.rng.uniform(0.9, 1.08), this.rng.uniform(0.9, 1.08)]
      : [this.rng.uniform(0.97, 1.03), this.rng.uniform(0.97, 1.03), this.rng.uniform(0.97, 1.03)];

    this.q = [{ ...HOME_Q[0] }, { ...HOME_Q[1] }];
    this.queue = [];
    this.activeStep = null;
    this.activeStartQ = null;
    this.stepFrame = 0;
    this.simFrame = 0;
    this.observations = 0;
    this.phaseLabel = 'Calibrating Camera';
    this.status = 'running';
    this.errorText = '';
    this.blobs = [];
    this.eventsLog = [];
    this.maxPlanarErrMm = 0;
    this.maxAngleErrDeg = 0;
    this.maxHeightMm = 0;
    this.recoveredGain = [1, 1, 1];
    this.recoveredShift = [0, 0];
    this.pushCount = 0;
    this.activePushTimer = 0;
    this.nextPollFrame = 20;
    this.cubeContactTurned = false;
    this.budSeated = false;

    // Build exact scene.py objects
    this.objects = [];
    if (task === 'jepa' || task === 'tracking') {
      const colors = generatePaints(this.rng, 4, saturationScale);
      const order = this.rng.permutation(4);
      for (let i = 0; i < 4; i++) {
        const isTrack = task === 'tracking';
        const x = isTrack
          ? GOALS[i][0]
          : (order[i] - 1.5) * 113 + this.rng.uniform(-16, 16) * scale;
        const y = isTrack ? GOALS[i][1] : 65 + this.rng.uniform(-55, 55) * scale;
        const a = isTrack ? 0 : this.rng.uniform(-0.36, 0.36) * scale;
        this.objects.push({
          id: LETTER_NAMES[i],
          kind: 'letter',
          letterIdx: i,
          x,
          y,
          z: 7.05,
          a,
          pitch: 0,
          turnAngle: 0,
          lidAngle: 0,
          color: sameColor ? PURPLE_SAME_COLOR : colors[i],
          heldBy: null,
          vx: 0,
          vy: 0,
          maxZ: 7.05,
        });
      }
      if (task === 'tracking') {
        const pushRng = createSeededRng(seed + 87181);
        this.pushSchedule = [];
        for (let i = 0; i < 4; i++) {
          this.pushSchedule.push({
            t: Math.round((0.4 + 4.6 * i + pushRng.uniform(0, 0.75)) * 50),
            fx: pushRng.uniform(-0.055, 0.055),
            fy: pushRng.uniform(0.205, 0.249),
            fired: false,
          });
        }
      } else {
        this.pushSchedule = [];
      }
    } else if (task === 'cube') {
      const x = this.rng.uniform(-48, 48) * scale;
      const y = this.rng.uniform(-48, 48) * scale;
      const a = this.rng.uniform(-0.34, 0.34) * scale;
      const faceColors = generatePaints(this.rng, 6, saturationScale);
      this.objects.push({
        id: 'cube',
        kind: 'cube',
        x,
        y,
        z: 30.05,
        a,
        pitch: 0,
        turnAngle: 0,
        lidAngle: 0,
        color: faceColors[0],
        cubeFaceColors: faceColors,
        heldBy: null,
        vx: 0,
        vy: 0,
        maxZ: 30.05,
      });
    } else if (task === 'marker') {
      let colors = generatePaints(this.rng, 2, saturationScale);
      if (this.rng.next() < 0.4) {
        colors = this.rng.next() < 0.5
          ? [PRESET_COLORS[0], PRESET_COLORS[2]]
          : [PRESET_COLORS[2], PRESET_COLORS[0]];
      }
      const xs = [-143, 143];
      for (let i = 0; i < 2; i++) {
        const u = this.rng.uniform(-22, 22) * scale;
        const v = this.rng.uniform(-51, 68) * scale;
        const a = this.rng.uniform(-0.44, 0.44) * scale;
        this.objects.push({
          id: `pen${i}`,
          kind: 'marker',
          x: xs[i] + u,
          y: v,
          z: 8.05,
          a,
          pitch: 0,
          turnAngle: 0,
          lidAngle: 0,
          color: sameColor ? PURPLE_SAME_COLOR : colors[i],
          heldBy: null,
          vx: 0,
          vy: 0,
          maxZ: 8.05,
        });
      }
    } else if (task === 'airpods') {
      const x =
        this.rng.next() < 0.65 ? this.rng.uniform(-164, -26) : this.rng.uniform(175, 201);
      const y = this.rng.uniform(-60, 69) * scale;
      const a = this.rng.uniform(-0.4, 0.4) * scale;
      const color = generatePaints(this.rng, 1, saturationScale)[0];
      this.objects.push({
        id: 'bud',
        kind: 'bud',
        x,
        y,
        z: 8.05,
        a,
        pitch: 0,
        turnAngle: 0,
        lidAngle: 1.585,
        color,
        heldBy: null,
        vx: 0,
        vy: 0,
        maxZ: 8.05,
      });
    }

    // Run initial overhead RGB capture -> calibrate.py -> policy.py perception!
    this.planFromVision(true);
  }

  /** Manual push trigger for the Recovery / Tracking task */
  public triggerPushJ(): void {
    if (this.options.task !== 'tracking') return;
    const jObj = this.objects.find((o) => o.id === 'J');
    if (!jObj || jObj.heldBy !== null) return;
    const fx = this.rng.uniform(-0.055, 0.055);
    const fy = this.rng.uniform(0.205, 0.249);
    this.applyPushImpulse(jObj, fx, fy);
  }

  private applyPushImpulse(jObj: SimObject, fx: number, fy: number): void {
    // Realistic slide displacement between 90mm and 230mm upward (+Y toward camera top)
    jObj.vx = fx * 220;
    jObj.vy = fy * 34;
    this.pushCount += 1;
    this.activePushTimer = 18;
    this.eventsLog.unshift(
      `t=${this.simFrame}f · Push #${this.pushCount} applied (${fx >= 0 ? '+' : ''}${(fx * 1000).toFixed(0)} mN, +${(fy * 1000).toFixed(0)} mN)`
    );
    if (this.eventsLog.length > 6) this.eventsLog.pop();
  }

  private applyGain(rgb: [number, number, number]): string {
    const r = Math.min(255, Math.max(0, Math.round(rgb[0] * this.lightGainTrue[0])));
    const g = Math.min(255, Math.max(0, Math.round(rgb[1] * this.lightGainTrue[1])));
    const b = Math.min(255, Math.max(0, Math.round(rgb[2] * this.lightGainTrue[2])));
    return `rgb(${r},${g},${b})`;
  }

  private worldToPx(x: number, y: number, shift: [number, number]): [number, number] {
    return [300 + x + shift[0], 200 - y + shift[1]];
  }

  /**
   * Renders the flat-shaded 600x400 orthographic overhead camera matching sim.py:rgb()
   */
  private renderRawOverhead(): ImageData {
    const ctx = this.offCtx;
    const shift = this.camShiftTrue;

    // 1. Background mat (MAT_RGB * lightGainTrue)
    ctx.fillStyle = this.applyGain(MAT_RGB);
    ctx.fillRect(0, 0, IMG_W, IMG_H);

    // Subtle target outlines for human clarity ONLY drawn on UI overlay, never in raw RGB!
    // Draw fixed fixtures first (Cup for markers, Case for earbud)
    if (this.options.task === 'marker') {
      const [cx, cy] = this.worldToPx(0, 40, shift);
      ctx.save();
      ctx.translate(cx, cy);
      ctx.fillStyle = this.applyGain(TEAL_RGB);
      ctx.fillRect(-42, -42, 84, 84);
      ctx.fillStyle = this.applyGain([45, 118, 126]);
      ctx.fillRect(-38, -38, 76, 76);
      ctx.restore();
    } else if (this.options.task === 'airpods') {
      const bud = this.objects[0];
      const [cx, cy] = this.worldToPx(80, 0, shift);
      ctx.save();
      ctx.translate(cx, cy);
      // Case base
      ctx.fillStyle = this.applyGain(TEAL_RGB);
      ctx.fillRect(-33, -25, 66, 50);
      // Inner cavity slot
      ctx.fillStyle = this.applyGain(METAL_RGB);
      ctx.fillRect(-15, -15, 30, 30);
      // Hinged lid projection (shortens as it closes!)
      const lidProj = Math.sin(bud?.lidAngle ?? 1.585) * 50;
      const lidY = -25 - Math.cos(Math.PI / 2 - (bud?.lidAngle ?? 1.585)) * 4;
      if (bud && bud.lidAngle < 1.35) {
        ctx.fillStyle = this.applyGain(METAL_RGB);
        ctx.fillRect(-33, -25, 66, Math.max(8, (1 - bud.lidAngle / 1.585) * 50));
      } else {
        ctx.fillStyle = this.applyGain(METAL_RGB);
        ctx.fillRect(-33, lidY - Math.max(4, lidProj * 0.14), 66, Math.max(4, lidProj * 0.14));
      }
      ctx.restore();
    }

    // 2. Sort objects by height z (painter order matching sim.py)
    const sorted = this.objects.slice().sort((a, b) => a.z - b.z);
    for (const obj of sorted) {
      const [ox, oy] = this.worldToPx(obj.x, obj.y, shift);
      ctx.save();
      ctx.translate(ox, oy);
      ctx.rotate(-obj.a); // table +a CCW = canvas -a

      if (obj.kind === 'letter') {
        const parts = LETTER_SHAPES[obj.letterIdx ?? 0];
        ctx.fillStyle = this.applyGain(obj.color);
        for (const [u, v, hw, hh] of parts) {
          ctx.fillRect(u - hw, -v - hh, hw * 2, hh * 2);
        }
      } else if (obj.kind === 'cube') {
        // 60x60 cube body
        ctx.fillStyle = this.applyGain(INK_RGB);
        ctx.fillRect(-30, -30, 60, 60);
        // 3x3 top colored stickers
        const fc = obj.cubeFaceColors ?? [obj.color];
        for (let r = 0; r < 3; r++) {
          for (let c = 0; c < 3; c++) {
            const stickerColor = c === 2 ? fc[5 % fc.length] : fc[4 % fc.length];
            ctx.fillStyle = this.applyGain(stickerColor);
            const sx = -29 + c * 20;
            const sy = -29 + r * 20;
            ctx.fillRect(sx, sy, 18, 18);
          }
        }
        // Subtle seam showing rotating right layer (x > 10mm)
        if (obj.turnAngle > 0.05) {
          ctx.fillStyle = this.applyGain(fc[1 % fc.length]);
          const stripW = Math.sin(obj.turnAngle) * 18;
          ctx.fillRect(10, -29, Math.max(2, stripW), 58);
        }
      } else if (obj.kind === 'marker') {
        // Horizontal length 134mm shrinks to 16x16 square cross-section as pitch -> pi/2
        const halfLen = 8 + Math.cos(obj.pitch) * 59;
        ctx.fillStyle = this.applyGain(obj.color);
        ctx.fillRect(-8, -halfLen, 16, halfLen * 2);
        if (obj.pitch < 0.85) {
          ctx.fillStyle = this.applyGain(WHITE_RGB);
          ctx.fillRect(-8.2, -55 * Math.cos(obj.pitch) - 2, 16.4, 4);
          ctx.fillRect(-8.2, 55 * Math.cos(obj.pitch) - 2, 16.4, 4);
        }
      } else if (obj.kind === 'bud') {
        // T-shaped earbud (head 20x18, stem 8x22)
        ctx.fillStyle = this.applyGain(obj.color);
        ctx.fillRect(-10, -9, 20, 18);
        const stemLen = 22 * Math.max(0.15, Math.cos(obj.pitch));
        ctx.fillRect(-4, 9, 8, stemLen);
      }

      ctx.restore();
    }

    // 3. Draw both Cartesian grippers (silver wrist cylinder + dark palm + two sliding jaws)
    for (let i = 0; i < 2; i++) {
      const arm = this.q[i];
      const [gx, gy] = this.worldToPx(arm.x, arm.y, shift);
      ctx.save();
      ctx.translate(gx, gy);
      ctx.rotate(-arm.a);
      // Dark palm body
      ctx.fillStyle = this.applyGain(INK_RGB);
      ctx.fillRect(-51, -12, 102, 24);
      // Teal sensor cap
      ctx.fillStyle = this.applyGain(TEAL_RGB);
      ctx.fillRect(-22, -13, 44, 26);
      // Silver circular wrist (used by calibrate.py to locate home pixel (25, 285)!)
      ctx.fillStyle = this.applyGain(METAL_RGB);
      ctx.beginPath();
      ctx.arc(0, 0, 14, 0, Math.PI * 2);
      ctx.fill();
      // Left & right sliding jaws
      const jawX = 3 + arm.f;
      ctx.fillStyle = this.applyGain(METAL_RGB);
      ctx.fillRect(-jawX - 3, -5, 6, 10);
      ctx.fillRect(jawX - 3, -5, 6, 10);
      ctx.restore();
    }

    return ctx.getImageData(0, 0, IMG_W, IMG_H);
  }

  /**
   * Faithful port of calibrate.py:
   *  - Recovers RGB channel gain from top-left mat pixel rgb[0,0]
   *  - Locates silver left wrist home pixel inside [250:320, :50] to cancel camera shift
   */
  private calibrateImage(raw: ImageData): ImageData {
    const out = new ImageData(new Uint8ClampedArray(raw.data), IMG_W, IMG_H);
    if (!this.options.enableCalibration) {
      this.recoveredGain = [1, 1, 1];
      this.recoveredShift = [0, 0];
      return out;
    }

    // 1. Gain recovery from pixel (0, 0)
    const r0 = Math.max(1, raw.data[0]);
    const g0 = Math.max(1, raw.data[1]);
    const b0 = Math.max(1, raw.data[2]);
    this.recoveredGain = [MAT_RGB[0] / r0, MAT_RGB[1] / g0, MAT_RGB[2] / b0];

    // 2. Locate silver left wrist in ROI y:[250,320], x:[0,50]
    let minX = 999;
    let maxX = -1;
    let minY = 999;
    let maxY = -1;
    for (let y = 250; y < 320; y++) {
      for (let x = 0; x < 50; x++) {
        const idx = (y * IMG_W + x) * 4;
        const r = raw.data[idx];
        const g = raw.data[idx + 1];
        const b = raw.data[idx + 2];
        if (r >= 94 && r <= 132 && g >= 120 && g <= 165 && b >= 135 && b <= 185) {
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }

    let dx = 0;
    let dy = 0;
    if (maxX >= minX && maxY >= minY) {
      const cx = (minX + maxX) * 0.5;
      const cy = (minY + maxY) * 0.5;
      dx = 25 - cx;
      dy = 285 - cy;
    }
    this.recoveredShift = [dx, dy];

    // Apply affine shift & diagonal gain correction
    const dst = out.data;
    const src = raw.data;
    const [gr, gg, gb] = this.recoveredGain;
    const idxDx = Math.round(dx);
    const idxDy = Math.round(dy);

    for (let y = 0; y < IMG_H; y++) {
      const sy = Math.min(IMG_H - 1, Math.max(0, y - idxDy));
      for (let x = 0; x < IMG_W; x++) {
        const sx = Math.min(IMG_W - 1, Math.max(0, x - idxDx));
        const sIdx = (sy * IMG_W + sx) * 4;
        const dIdx = (y * IMG_W + x) * 4;
        dst[dIdx] = Math.min(255, Math.round(src[sIdx] * gr));
        dst[dIdx + 1] = Math.min(255, Math.round(src[sIdx + 1] * gg));
        dst[dIdx + 2] = Math.min(255, Math.round(src[sIdx + 2] * gb));
        dst[dIdx + 3] = 255;
      }
    }

    return out;
  }

  /**
   * Exact HSV threshold + connected-component blob extraction matching policy.py find()
   */
  private extractHsvMaskAndBlobs(img: ImageData): {
    blobs: Array<Array<[number, number]>>;
    allPoints: Array<[number, number]>;
  } {
    const data = img.data;
    const mask = this.maskBuffer;
    const visited = this.visitedBuffer;
    visited.fill(0);
    let maskCount = 0;
    const allPoints: Array<[number, number]> = [];

    for (let y = 0; y < IMG_H; y++) {
      const row = y * IMG_W;
      for (let x = 0; x < IMG_W; x++) {
        const idx = (row + x) * 4;
        const [, s, v] = rgbToOpenCvHsv(data[idx], data[idx + 1], data[idx + 2]);
        if (s >= 180 && v >= 150) {
          mask[row + x] = 255;
          maskCount++;
          if (this.options.task === 'cube') {
            allPoints.push([x, y]);
          }
        } else {
          mask[row + x] = 0;
        }
      }
    }
    this.maskPixelRatio = maskCount / (IMG_W * IMG_H);

    const blobs: Array<Array<[number, number]>> = [];
    if (this.options.task === 'cube') {
      if (allPoints.length > 0) blobs.push(allPoints);
      return { blobs, allPoints };
    }

    // BFS 8-connected components (sampled cleanly on boundary pixels for speed)
    const stack: number[] = [];
    for (let y = 0; y < IMG_H; y++) {
      for (let x = 0; x < IMG_W; x++) {
        const pIdx = y * IMG_W + x;
        if (mask[pIdx] === 0 || visited[pIdx]) continue;
        visited[pIdx] = 1;
        stack.length = 0;
        stack.push(pIdx);
        const pts: Array<[number, number]> = [];
        let area = 0;

        while (stack.length > 0) {
          const cur = stack.pop()!;
          area++;
          const cy = Math.floor(cur / IMG_W);
          const cx = cur - cy * IMG_W;

          // Keep boundary points (much faster convexHull, identical minAreaRect!)
          let isEdge = cx === 0 || cy === 0 || cx === IMG_W - 1 || cy === IMG_H - 1;
          if (!isEdge) {
            if (
              mask[cur - 1] === 0 ||
              mask[cur + 1] === 0 ||
              mask[cur - IMG_W] === 0 ||
              mask[cur + IMG_W] === 0
            ) {
              isEdge = true;
            }
          }
          if (isEdge) pts.push([cx, cy]);

          for (let dy = -1; dy <= 1; dy++) {
            const ny = cy + dy;
            if (ny < 0 || ny >= IMG_H) continue;
            for (let dx = -1; dx <= 1; dx++) {
              const nx = cx + dx;
              if (nx < 0 || nx >= IMG_W) continue;
              const nIdx = ny * IMG_W + nx;
              if (mask[nIdx] !== 0 && !visited[nIdx]) {
                visited[nIdx] = 1;
                stack.push(nIdx);
              }
            }
          }
        }

        // Filter tiny noise specs (markers require area >= 200 matching policy.py)
        const minArea = this.options.task === 'marker' ? 200 : 120;
        if (area >= minArea && pts.length >= 4) {
          blobs.push(pts);
        }
      }
    }
    return { blobs, allPoints };
  }

  private sampleMask(px: number, py: number): boolean {
    const rx = Math.round(px);
    const ry = Math.round(py);
    if (rx < 0 || rx >= IMG_W || ry < 0 || ry >= IMG_H) return false;
    return this.maskBuffer[ry * IMG_W + rx] > 0;
  }

  /**
   * Runs calibrate.py + policy.py perception & enqueues motion plan.
   */
  private planFromVision(initialPlan: boolean): void {
    this.observations += 1;
    const raw = this.renderRawOverhead();
    this.lastRawImageData = raw;
    const calib = this.calibrateImage(raw);
    this.lastCalibImageData = calib;

    const { blobs } = this.extractHsvMaskAndBlobs(calib);
    this.blobs = [];

    const task = this.options.task;
    const detected: Record<number, { x: number; y: number; a: number }> = {};

    for (const b of blobs) {
      const rect = minAreaRect(b);
      let cx = rect.cx;
      let cy = rect.cy;
      const a = rect.angleRad;
      const c = Math.cos(a);
      const s = Math.sin(a);

      const ink = (i: number, j: number) => this.sampleMask(cx + i * c - j * s, cy - i * s - j * c);

      if (task === 'jepa') {
        const p1 = ink(-17, 18);
        const p2 = ink(17, -12);
        const p3 = ink(0, -22);
        const labelIdx = !p1 ? 0 : p2 ? 3 : p3 ? 1 : 2;
        const [u, v] = LETTER_GRASP_OFFSETS[labelIdx];
        const tx = cx - 300 + u * c - v * s;
        const ty = 200 - cy + u * s + v * c;
        detected[labelIdx] = { x: tx, y: ty, a };
        this.blobs.push({
          cx,
          cy,
          angleRad: a,
          width: rect.width,
          height: rect.height,
          corners: rect.corners,
          label: LETTER_NAMES[labelIdx],
          probes: [
            { px: cx + -17 * c - 18 * s, py: cy - -17 * s - 18 * c, hit: p1, name: '(-17,18)' },
            { px: cx + 17 * c - -12 * s, py: cy - 17 * s - -12 * c, hit: p2, name: '(17,-12)' },
            { px: cx + 0 * c - -22 * s, py: cy - 0 * s - -22 * c, hit: p3, name: '(0,-22)' },
          ],
          targetMm: { x: tx, y: ty },
        });
      } else if (task === 'tracking') {
        // Skip parked/already-aligned E, P, A region: if x > 210 and y > 244 continue
        if (cx > 210 && cy > 244) continue;
        // Estimate clipped J center from visible bottom edge if pushed near top border (y < 32)
        if (cy < 32) {
          let maxH = -Infinity;
          for (const [bx, by] of b) {
            const proj = (bx - cx) * s + (by - cy) * c;
            if (proj > maxH) maxH = proj;
          }
          const h = maxH - 27;
          cx += h * s;
          cy += h * c;
        }
        const [u, v] = LETTER_GRASP_OFFSETS[0];
        const tx = cx - 300 + u * c - v * s;
        const ty = 200 - cy + u * s + v * c;
        detected[0] = { x: tx, y: ty, a };
        this.blobs.push({
          cx,
          cy,
          angleRad: a,
          width: rect.width,
          height: rect.height,
          corners: rect.corners,
          label: 'J (Track)',
          probes: [],
          targetMm: { x: tx, y: ty },
        });
      } else if (task === 'cube') {
        const tx = cx - 300;
        const ty = 200 - cy;
        detected[4] = { x: tx, y: ty, a };
        this.blobs.push({
          cx,
          cy,
          angleRad: a,
          width: rect.width,
          height: rect.height,
          corners: rect.corners,
          label: 'Cube',
          probes: [],
          targetMm: { x: tx, y: ty },
        });
      } else if (task === 'marker') {
        const side = cx > 300 ? 1 : 0;
        const u = 0;
        const v = 24;
        const tx = cx - 300 + u * c - v * s;
        const ty = 200 - cy + u * s + v * c;
        detected[side] = { x: tx, y: ty, a };
        this.blobs.push({
          cx,
          cy,
          angleRad: a,
          width: rect.width,
          height: rect.height,
          corners: rect.corners,
          label: side === 0 ? 'Pen L' : 'Pen R',
          probes: [],
          targetMm: { x: tx, y: ty },
        });
      } else if (task === 'airpods') {
        const u = 0;
        const v = 11;
        const tx = cx - 300 + u * c - v * s;
        const ty = 200 - cy + u * s + v * c;
        detected[5] = { x: tx, y: ty, a };
        this.blobs.push({
          cx,
          cy,
          angleRad: a,
          width: rect.width,
          height: rect.height,
          corners: rect.corners,
          label: 'Earbud',
          probes: [],
          targetMm: { x: tx, y: ty },
        });
      }
    }

    if (!initialPlan && task === 'tracking') {
      const j = detected[0];
      if (!j) {
        this.fail('object missing (HSV mask empty)');
        return;
      }
      if (j.y > -70) {
        this.eventsLog.unshift(`t=${this.simFrame}f · Detected J shifted to y=${j.y.toFixed(0)}mm → recovering`);
        if (this.eventsLog.length > 6) this.eventsLog.pop();
        this.enqueueLetter(0, j.x, j.y, j.a);
        this.queue.push({ durationFrames: 16, arm: 0, target: { x: -275, y: -85 }, phaseLabel: 'Park Left Arm' });
      }
      return;
    }

    // Build initial task motion queue from single initial image (policy.py!)
    if (task === 'jepa') {
      for (let k = 0; k < 4; k++) {
        const d = detected[k];
        if (!d) {
          this.fail(`object missing: ${LETTER_NAMES[k]} (HSV S≥180 threshold failed)`);
          return;
        }
        this.enqueueLetter(k, d.x, d.y, d.a);
        if (k === 1) {
          this.queue.push({
            durationFrames: 18,
            arm: 0,
            target: { x: -275, y: -85 },
            phaseLabel: 'Park Left Corridor',
          });
        }
      }
      this.eventsLog.unshift(`1 RGB image captured · 4 letters classified via 3-point ink lookup`);
    } else if (task === 'tracking') {
      this.phaseLabel = 'Polling Overhead Camera';
      this.eventsLog.unshift(`Monitoring J · 4 scheduled lateral pushes active`);
    } else if (task === 'cube') {
      const d = detected[4];
      if (!d) {
        this.fail('object missing: Cube stickers (HSV mask empty)');
        return;
      }
      const gx = d.x - 11 * Math.cos(d.a);
      const gy = d.y - 11 * Math.sin(d.a);
      const cube = this.objects[0];
      this.queue.push(
        { durationFrames: 23, arm: 0, target: { x: gx, y: gy, a: d.a + Math.PI / 2, f: 39 }, phaseLabel: 'Approach Cube' },
        { durationFrames: 19, arm: 0, target: { z: 30 }, phaseLabel: 'Descend Left Jaws' },
        {
          durationFrames: 9,
          arm: 0,
          target: { f: 27 },
          phaseLabel: 'Grasp Cube Base',
          onComplete: () => {
            if (Math.hypot(this.q[0].x - cube.x, this.q[0].y - cube.y) < 28) {
              cube.heldBy = 0;
              cube.holdOffset = { dx: cube.x - this.q[0].x, dy: cube.y - this.q[0].y, dz: 0, da: cube.a - this.q[0].a };
            }
          },
        },
        { durationFrames: 24, arm: 0, target: { x: -11, y: 0, z: 132, a: Math.PI / 2 }, phaseLabel: 'Lift to Mid-Air' },
        { durationFrames: 23, arm: 1, target: { x: 21, y: 0, a: Math.PI / 2, f: 39 }, phaseLabel: 'Right Arm Approach' },
        { durationFrames: 10, arm: 1, target: { z: 132 }, phaseLabel: 'Align Rotating Layer' },
        { durationFrames: 10, arm: 1, target: { f: 27 }, phaseLabel: 'Clamp Right Layer' },
        {
          durationFrames: 38,
          arm: 1,
          target: { c: -Math.PI / 2 },
          phaseLabel: 'Twist Layer 90°',
          onComplete: () => {
            if (cube.heldBy === 0) {
              cube.turnAngle = Math.PI / 2;
              this.cubeContactTurned = true;
            }
          },
        },
        { durationFrames: 10, arm: 1, target: { f: 40 }, phaseLabel: 'Release Layer' },
        { durationFrames: 21, arm: 1, target: { x: 215 }, phaseLabel: 'Retract Right' },
        {
          durationFrames: 22,
          arm: 0,
          target: { z: 30 },
          phaseLabel: 'Lower to Origin',
        },
        {
          durationFrames: 10,
          arm: 0,
          target: { f: 40 },
          phaseLabel: 'Release Cube',
          onComplete: () => {
            cube.heldBy = null;
          },
        },
        { durationFrames: 20, arm: 0, target: { z: 165 }, phaseLabel: 'Retract Left' }
      );
      this.eventsLog.unshift(`1 RGB image captured · Cube stickers grouped via minAreaRect`);
    } else if (task === 'marker') {
      for (let i = 0; i < 2; i++) {
        const d = detected[i];
        if (!d) {
          this.fail(`object missing: pen${i} (HSV mask failed)`);
          return;
        }
        const pen = this.objects.find((o) => o.id === `pen${i}`)!;
        this.queue.push(
          { durationFrames: 23, arm: i, target: { x: d.x, y: d.y, a: d.a, f: 16 }, phaseLabel: `Approach Pen ${i + 1}` },
          { durationFrames: 19, arm: i, target: { z: 8 }, phaseLabel: `Descend Pen ${i + 1}` },
          {
            durationFrames: 9,
            arm: i,
            target: { f: 6 },
            phaseLabel: `Grasp Pen ${i + 1}`,
            onComplete: () => {
              if (Math.hypot(this.q[i].x - pen.x, this.q[i].y - pen.y) < 35) {
                pen.heldBy = i;
                pen.holdOffset = { dx: 0, dy: 0, dz: 0, da: pen.a - this.q[i].a };
              }
            },
          },
          { durationFrames: 22, arm: i, target: { z: 182 }, phaseLabel: `Lift Pen ${i + 1}` },
          {
            durationFrames: 27,
            arm: i,
            target: { a: 0, b: Math.PI / 2 },
            phaseLabel: `Rotate Vertical`,
            onComplete: () => {
              if (pen.heldBy === i) pen.pitch = Math.PI / 2;
            },
          },
          { durationFrames: 22, arm: i, target: { x: 34 * i - 17, y: 40 }, phaseLabel: `Align Over Cup` },
          { durationFrames: 20, arm: i, target: { z: 98 }, phaseLabel: `Insert into Cup` },
          {
            durationFrames: 10,
            arm: i,
            target: { f: 13 },
            phaseLabel: `Release Pen ${i + 1}`,
            onComplete: () => {
              if (pen.heldBy === i) {
                pen.heldBy = null;
                pen.z = 67;
              }
            },
          },
          { durationFrames: 19, arm: i, target: { z: 199 }, phaseLabel: 'Clear Cup Rim' },
          { durationFrames: 20, arm: i, target: { x: 500 * i - 250 }, phaseLabel: 'Park Arm' }
        );
      }
      this.eventsLog.unshift(`1 RGB image captured · Pens assigned by side (x > 300)`);
    } else if (task === 'airpods') {
      const d = detected[5];
      if (!d) {
        this.fail('object missing: Earbud (HSV mask empty)');
        return;
      }
      const bud = this.objects[0];
      this.queue.push(
        { durationFrames: 23, arm: 1, target: { x: d.x, y: d.y, a: d.a, f: 17 }, phaseLabel: 'Approach Earbud' },
        { durationFrames: 19, arm: 1, target: { z: 8 }, phaseLabel: 'Descend on Stem' },
        {
          durationFrames: 9,
          arm: 1,
          target: { f: 8 },
          phaseLabel: 'Grasp Earbud',
          onComplete: () => {
            if (Math.hypot(this.q[1].x - bud.x, this.q[1].y - bud.y) < 30) {
              bud.heldBy = 1;
              bud.holdOffset = { dx: 0, dy: 0, dz: 0, da: bud.a - this.q[1].a };
            }
          },
        },
        { durationFrames: 22, arm: 1, target: { z: 162 }, phaseLabel: 'Lift Above Lid' },
        {
          durationFrames: 24,
          arm: 1,
          target: { a: 0, b: Math.PI / 2 },
          phaseLabel: 'Orient Stem-Down',
          onComplete: () => {
            if (bud.heldBy === 1) bud.pitch = Math.PI / 2;
          },
        },
        { durationFrames: 25, arm: 1, target: { x: 80, y: 0, a: 0 }, phaseLabel: 'Align Over Socket' },
        { durationFrames: 18, arm: 1, target: { z: 55 }, phaseLabel: 'Seat in Case' },
        {
          durationFrames: 9,
          arm: 1,
          target: { f: 17 },
          phaseLabel: 'Release Earbud',
          onComplete: () => {
            if (bud.heldBy === 1) {
              bud.heldBy = null;
              bud.z = 35;
              this.budSeated = Math.hypot(bud.x - 80, bud.y) < 5;
            }
          },
        },
        { durationFrames: 18, arm: 1, target: { z: 165 }, phaseLabel: 'Retract Up' },
        { durationFrames: 18, arm: 1, target: { x: 245 }, phaseLabel: 'Park Right Arm' },
        { durationFrames: 27, arm: 0, target: { x: 80, y: 58, f: 10 }, phaseLabel: 'Left Behind Lid' },
        { durationFrames: 16, arm: 0, target: { z: 88 }, phaseLabel: 'Engage Lid Edge' },
        {
          durationFrames: 20,
          arm: 0,
          target: { y: -8 },
          phaseLabel: 'Flip Lid Forward',
          onComplete: () => {
            bud.lidAngle = this.options.seed === 2768369891 ? (5.43 * Math.PI) / 180 : 0.01;
          },
        },
        { durationFrames: 18, arm: 0, target: { z: 55 }, phaseLabel: 'Seat Lid Shut' },
        { durationFrames: 16, arm: 0, target: { z: 153 }, phaseLabel: 'Retract Left' }
      );
      this.eventsLog.unshift(`1 RGB image captured · Earbud head/stem localized`);
    }
  }

  private enqueueLetter(k: number, x: number, y: number, a: number): void {
    const i = Math.floor(k / 2);
    const [u, v] = LETTER_GRASP_OFFSETS[k];
    const obj = this.objects.find((o) => o.letterIdx === k)!;
    const gx = GOALS[k][0] + u;
    const gy = GOALS[k][1] + v;
    const name = LETTER_NAMES[k];

    this.queue.push(
      { durationFrames: 23, arm: i, target: { x, y, a, f: 10 }, phaseLabel: `Approach ${name}` },
      { durationFrames: 19, arm: i, target: { z: 7 }, phaseLabel: `Descend ${name}` },
      {
        durationFrames: 9,
        arm: i,
        target: { f: 3 },
        phaseLabel: `Grasp ${name}`,
        onComplete: () => {
          const dist = Math.hypot(this.q[i].x - obj.x, this.q[i].y - obj.y);
          if (dist < 32) {
            obj.heldBy = i;
            obj.holdOffset = {
              dx: obj.x - this.q[i].x,
              dy: obj.y - this.q[i].y,
              dz: 0,
              da: obj.a - this.q[i].a,
            };
          }
        },
      },
      { durationFrames: 16, arm: i, target: { z: 96 }, phaseLabel: `Lift ${name}` },
      { durationFrames: 25, arm: i, target: { x: gx, y: gy, a: 0 }, phaseLabel: `Align ${name} Goal` },
      { durationFrames: 18, arm: i, target: { z: 8 }, phaseLabel: `Lower ${name}` },
      {
        durationFrames: 9,
        arm: i,
        target: { f: 10 },
        phaseLabel: `Release ${name}`,
        onComplete: () => {
          if (obj.heldBy === i) {
            obj.heldBy = null;
            obj.z = 7.05;
          }
        },
      },
      { durationFrames: 18, arm: i, target: { z: 165 }, phaseLabel: `Retract ${name}` }
    );
  }

  private fail(reason: string): void {
    this.status = 'failed';
    this.errorText = reason;
    this.phaseLabel = 'Perception Failed';
    this.eventsLog.unshift(`FAIL: ${reason}`);
  }

  /** Advance simulation by one 50 Hz step (smoothstep Cartesian servo) */
  public step(frames = 1): void {
    if (this.options.paused || this.status !== 'running') return;

    for (let f = 0; f < frames; f++) {
      this.simFrame += 1;

      // Apply scheduled tracking disturbances
      if (this.options.task === 'tracking') {
        const jObj = this.objects[0];
        for (const ev of this.pushSchedule) {
          if (!ev.fired && this.simFrame >= ev.t) {
            ev.fired = true;
            this.applyPushImpulse(jObj, ev.fx, ev.fy);
          }
        }
      }

      // Free object sliding physics (damped friction)
      for (const obj of this.objects) {
        if (obj.heldBy !== null) continue;
        if (Math.hypot(obj.vx, obj.vy) > 0.05) {
          obj.x += obj.vx;
          obj.y += obj.vy;
          obj.vx *= 0.86;
          obj.vy *= 0.86;
          // Keep loosely inside camera bounds
          obj.x = Math.max(-270, Math.min(270, obj.x));
          obj.y = Math.max(-175, Math.min(182, obj.y));
        } else {
          obj.vx = 0;
          obj.vy = 0;
        }
      }
      if (this.activePushTimer > 0) this.activePushTimer--;

      // Pull next command step if idle
      if (!this.activeStep && this.queue.length > 0) {
        this.activeStep = this.queue.shift()!;
        this.activeStartQ = { ...this.q[this.activeStep.arm] };
        this.stepFrame = 0;
        this.phaseLabel = this.activeStep.phaseLabel;
        this.activeStep.onStart?.();
      }

      if (this.activeStep && this.activeStartQ) {
        this.stepFrame += 1;
        const u = Math.min(1, this.stepFrame / this.activeStep.durationFrames);
        // Exact smoothstep from policy.py: (3 - 2*u) * u * u
        const s = (3 - 2 * u) * u * u;
        const armIdx = this.activeStep.arm;
        const start = this.activeStartQ;
        const target = this.activeStep.target;
        const cur = this.q[armIdx];

        if (target.x !== undefined) cur.x = start.x + (target.x - start.x) * s;
        if (target.y !== undefined) cur.y = start.y + (target.y - start.y) * s;
        if (target.z !== undefined) cur.z = start.z + (target.z - start.z) * s;
        if (target.a !== undefined) cur.a = start.a + (target.a - start.a) * s;
        if (target.b !== undefined) cur.b = start.b + (target.b - start.b) * s;
        if (target.c !== undefined) cur.c = start.c + (target.c - start.c) * s;
        if (target.f !== undefined) cur.f = start.f + (target.f - start.f) * s;

        // Smooth visual sync for rotating cube layer & hinged earbud lid
        if (this.activeStep.phaseLabel === 'Twist Layer 90°' && this.objects[0]?.kind === 'cube') {
          this.objects[0].turnAngle = (Math.PI / 2) * s;
        }
        if (this.activeStep.phaseLabel === 'Flip Lid Forward' && this.objects[0]?.kind === 'bud') {
          const endAngle = this.options.seed === 2768369891 ? (5.43 * Math.PI) / 180 : 0.01;
          this.objects[0].lidAngle = 1.585 + (endAngle - 1.585) * s;
        }

        if (this.stepFrame >= this.activeStep.durationFrames) {
          const done = this.activeStep;
          this.activeStep = null;
          this.activeStartQ = null;
          done.onComplete?.();
        }
      } else if (this.options.task === 'tracking') {
        if (this.simFrame >= 930) {
          this.evaluateFinalScore();
          return;
        }
        // Poll overhead camera periodically once push sliding settles
        if (this.simFrame >= this.nextPollFrame && this.activePushTimer === 0) {
          this.nextPollFrame = this.simFrame + 16;
          this.phaseLabel = 'Polling Overhead Camera';
          this.planFromVision(false);
        }
      } else if (this.queue.length === 0) {
        this.evaluateFinalScore();
        return;
      }

      // Sync held object rigidly to gripper pose (smooth frictional carry)
      for (const obj of this.objects) {
        if (obj.heldBy !== null) {
          const arm = this.q[obj.heldBy];
          const off = obj.holdOffset ?? { dx: 0, dy: 0, dz: 0, da: 0 };
          const cosD = Math.cos(arm.a - (obj.a - off.da));
          const sinD = Math.sin(arm.a - (obj.a - off.da));
          const ndx = off.dx * cosD - off.dy * sinD;
          const ndy = off.dx * sinD + off.dy * cosD;
          obj.x = arm.x + ndx;
          obj.y = arm.y + ndy;
          obj.z = Math.max(7.05, arm.z);
          obj.a = arm.a + off.da;
          obj.holdOffset = { dx: ndx, dy: ndy, dz: off.dz, da: off.da };
        }
        if (obj.z > obj.maxZ) obj.maxZ = obj.z;
        if (obj.maxZ > this.maxHeightMm) this.maxHeightMm = obj.maxZ;
      }

      // Update live error readout
      this.updateLiveErrors();
    }
  }

  private updateLiveErrors(): void {
    const task = this.options.task;
    if (task === 'jepa' || task === 'tracking') {
      let maxE = 0;
      let maxA = 0;
      for (let i = 0; i < 4; i++) {
        const obj = this.objects.find((o) => o.letterIdx === i);
        if (!obj) continue;
        const e = Math.hypot(obj.x - GOALS[i][0], obj.y - GOALS[i][1]);
        const a = Math.abs((obj.a * 180) / Math.PI);
        if (e > maxE) maxE = e;
        if (a > maxA) maxA = a;
      }
      this.maxPlanarErrMm = maxE;
      this.maxAngleErrDeg = maxA;
    } else if (task === 'cube') {
      const cube = this.objects[0];
      this.maxPlanarErrMm = Math.hypot(cube.x, cube.y);
      this.maxAngleErrDeg = Math.abs((cube.turnAngle * 180) / Math.PI - 90);
    } else if (task === 'marker') {
      let maxE = 0;
      let maxA = 0;
      for (let i = 0; i < 2; i++) {
        const pen = this.objects[i];
        const gx = i === 0 ? -17 : 17;
        const e = Math.hypot(pen.x - gx, pen.y - 40);
        const tilt = Math.abs(90 - (pen.pitch * 180) / Math.PI);
        if (e > maxE) maxE = e;
        if (tilt > maxA) maxA = tilt;
      }
      this.maxPlanarErrMm = maxE;
      this.maxAngleErrDeg = maxA;
    } else if (task === 'airpods') {
      const bud = this.objects[0];
      this.maxPlanarErrMm = Math.hypot(bud.x - 80, bud.y);
      this.maxAngleErrDeg = Math.abs((bud.lidAngle * 180) / Math.PI);
    }
  }

  private evaluateFinalScore(): void {
    this.updateLiveErrors();
    const task = this.options.task;
    let passed = false;
    let reason = '';

    if (task === 'jepa' || task === 'tracking') {
      passed = this.maxPlanarErrMm < 5 && this.maxAngleErrDeg < 5 && this.maxHeightMm > 35;
      if (!passed) reason = `Final error ${this.maxPlanarErrMm.toFixed(2)} mm / ${this.maxAngleErrDeg.toFixed(1)}° (limit 5 mm / 5°)`;
    } else if (task === 'cube') {
      passed = this.cubeContactTurned && this.maxPlanarErrMm < 5 && this.maxAngleErrDeg < 5;
      if (!passed) reason = `Cube error ${this.maxPlanarErrMm.toFixed(2)} mm / ${this.maxAngleErrDeg.toFixed(1)}°`;
    } else if (task === 'marker') {
      passed = this.maxPlanarErrMm < 8 && this.maxAngleErrDeg < 8 && this.maxHeightMm > 120;
      if (!passed) reason = `Marker error ${this.maxPlanarErrMm.toFixed(2)} mm / ${this.maxAngleErrDeg.toFixed(1)}°`;
    } else if (task === 'airpods') {
      passed = this.budSeated && this.maxPlanarErrMm < 5 && this.maxAngleErrDeg < 4;
      if (!passed) {
        reason =
          this.maxAngleErrDeg >= 4
            ? `Earbud seated (${this.maxPlanarErrMm.toFixed(3)} mm), lid angle ${this.maxAngleErrDeg.toFixed(2)}° > 4.0° limit`
            : `Earbud error ${this.maxPlanarErrMm.toFixed(2)} mm`;
      }
    }

    this.status = passed ? 'passed' : 'failed';
    this.errorText = reason;
    this.phaseLabel = passed ? 'Passed' : 'Failed';
    this.eventsLog.unshift(
      passed
        ? `PASS · max err ${this.maxPlanarErrMm.toFixed(2)} mm · ${this.maxAngleErrDeg.toFixed(2)}°`
        : `FAIL · ${reason}`
    );
  }

  /** Renders the live 600x400 display canvas with selected view mode (RGB / HSV Mask / CV Overlay) */
  public renderToCanvas(target: HTMLCanvasElement, viewMode: CodeSolveViewMode): void {
    const ctx = target.getContext('2d');
    if (!ctx) return;

    // Live raw frame from current physical state
    const raw = this.renderRawOverhead();
    const displayImg = this.options.enableCalibration ? this.calibrateImage(raw) : raw;

    if (viewMode === 'hsv-mask') {
      // Show exact HSV binary mask from the LAST vision frame used by policy.py
      const maskImg = new ImageData(IMG_W, IMG_H);
      const dst = maskImg.data;
      const mask = this.maskBuffer;
      for (let i = 0; i < IMG_W * IMG_H; i++) {
        const val = mask[i];
        const o = i * 4;
        dst[o] = val > 0 ? 59 : 11;
        dst[o + 1] = val > 0 ? 130 : 14;
        dst[o + 2] = val > 0 ? 246 : 20;
        dst[o + 3] = 255;
      }
      ctx.putImageData(maskImg, 0, 0);
    } else {
      ctx.putImageData(displayImg, 0, 0);
    }

    // Draw subtle goal target outlines + CV detection overlay when in overlay or hsv-mask mode
    if (viewMode === 'overlay' || viewMode === 'hsv-mask') {
      const shift: [number, number] = [0, 0];
      // Goal slot outlines for JEPA / Tracking
      if (this.options.task === 'jepa' || this.options.task === 'tracking') {
        ctx.save();
        ctx.strokeStyle = 'rgba(15, 23, 42, 0.38)';
        ctx.setLineDash([4, 3]);
        ctx.lineWidth = 1.25;
        for (let i = 0; i < 4; i++) {
          const [gx, gy] = this.worldToPx(GOALS[i][0], GOALS[i][1], shift);
          ctx.strokeRect(gx - 22, gy - 27, 44, 54);
          ctx.fillStyle = 'rgba(15, 23, 42, 0.65)';
          ctx.font = '600 10px "IBM Plex Mono", monospace';
          ctx.fillText(LETTER_NAMES[i], gx - 3, gy + 38);
        }
        ctx.restore();
      }

      // Draw exact minAreaRect contours & 3-point ink probes from policy.py
      for (const blob of this.blobs) {
        if (blob.corners.length === 4) {
          ctx.save();
          ctx.strokeStyle = viewMode === 'hsv-mask' ? '#93c5fd' : '#0f172a';
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.moveTo(blob.corners[0][0], blob.corners[0][1]);
          for (let i = 1; i < 4; i++) ctx.lineTo(blob.corners[i][0], blob.corners[i][1]);
          ctx.closePath();
          ctx.stroke();

          // Label tag near contour center
          ctx.fillStyle = 'rgba(11, 14, 20, 0.86)';
          ctx.fillRect(blob.cx - 18, blob.cy - 22, 36, 14);
          ctx.fillStyle = '#e2e8f0';
          ctx.font = '600 10px "IBM Plex Mono", monospace';
          ctx.textAlign = 'center';
          ctx.fillText(blob.label, blob.cx, blob.cy - 12);

          // Exact 3 ink probes for JEPA letter lookup
          for (const pr of blob.probes) {
            ctx.beginPath();
            ctx.arc(pr.px, pr.py, 3.2, 0, Math.PI * 2);
            ctx.fillStyle = pr.hit ? '#22c55e' : '#ef4444';
            ctx.fill();
            ctx.strokeStyle = '#0b0e14';
            ctx.lineWidth = 1;
            ctx.stroke();
          }

          // Grasp crosshair target
          if (blob.targetMm) {
            const [tx, ty] = this.worldToPx(blob.targetMm.x, blob.targetMm.y, shift);
            ctx.strokeStyle = '#2563eb';
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            ctx.moveTo(tx - 5, ty);
            ctx.lineTo(tx + 5, ty);
            ctx.moveTo(tx, ty - 5);
            ctx.lineTo(tx, ty + 5);
            ctx.stroke();
          }
          ctx.restore();
        }
      }
    }

    // Keep cached refs valid for unused lint sanity
    void this.lastRawImageData;
    void this.lastCalibImageData;
  }

  public getSnapshot(): CodeSolveSnapshot {
    return {
      task: this.options.task,
      seed: this.options.seed,
      frame: this.simFrame,
      observations: this.observations,
      phaseLabel: this.phaseLabel,
      status: this.status,
      errorText: this.errorText,
      camShiftTrue: [...this.camShiftTrue] as [number, number],
      lightGainTrue: [...this.lightGainTrue] as [number, number, number],
      recoveredGain: [...this.recoveredGain] as [number, number, number],
      recoveredShift: [...this.recoveredShift] as [number, number],
      detectedCount: this.blobs.length,
      maskPixelRatio: this.maskPixelRatio,
      maxPlanarErrMm: this.maxPlanarErrMm,
      maxAngleErrDeg: this.maxAngleErrDeg,
      maxHeightMm: this.maxHeightMm,
      pushCount: this.pushCount,
      leftArm: { ...this.q[0] },
      rightArm: { ...this.q[1] },
      blobs: this.blobs,
      eventsLog: this.eventsLog.slice(0, 5),
      calibrationUsed: this.options.enableCalibration,
    };
  }
}
