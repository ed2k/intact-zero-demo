import { useEffect, useRef, useState } from 'react';
import {
  ChevronDown,
  ChevronUp,
  ExternalLink,
  Pause,
  Play,
  RotateCcw,
  Shuffle,
  Zap,
} from 'lucide-react';
import {
  CodeSolveJepaSimulator,
  IMG_H,
  IMG_W,
  MANIFEST_SEEDS,
  PUBLISHED_BENCHMARKS,
  type CodeSolveOptions,
  type CodeSolveSnapshot,
  type CodeSolveTask,
  type CodeSolveViewMode,
} from '../sim/codeSolveJepa';

interface CodeSolveJepaDemoProps {
  onSwitchToIntactZero: () => void;
}

const TASKS: Array<{ id: CodeSolveTask; label: string; shortDesc: string }> = [
  { id: 'jepa', label: 'Arrange JEPA', shortDesc: '4 letters · 1 RGB frame' },
  { id: 'cube', label: 'Cube Face 90°', shortDesc: 'Bimanual twist · 1 frame' },
  { id: 'marker', label: 'Markers in Cup', shortDesc: 'Upright insert · 1 frame' },
  { id: 'airpods', label: 'Earbud & Lid', shortDesc: 'Seat & close lid · 1 frame' },
  { id: 'tracking', label: 'Recovery (4×)', shortDesc: '4 pushes · camera polling' },
];

const PYTHON_EXCERPT = `mask = cv2.inRange(cv2.cvtColor(im, cv2.COLOR_RGB2HSV), (0, 180, 150), (180, 255, 255))
(x, y), _, a = cv2.minAreaRect(b)
a = ((45 - a) % 90 - 45) * pi / 180
ink = lambda i, j: mask[round(y - i * sin(a) - j * cos(a)), round(x + i * cos(a) - j * sin(a))]
label = 0 if not ink(-17, 18) else 3 if ink(17, -12) else 1 if ink(0, -22) else 2
q[i] = p + (r - p) * (3 - 2 * u) * u * u   # smoothstep servo interpolation`;

const COMPARISON_ROWS: Array<{
  dimension: string;
  intactZero: string;
  codeSolveJepa: string;
}> = [
  {
    dimension: 'Camera Inputs',
    intactZero: '3 RGB-D views (overhead + 2 wrist)',
    codeSolveJepa: '1 flat orthographic RGB (600×400, 1 mm/px)',
  },
  {
    dimension: 'Representation',
    intactZero: 'Learned JEPA latent z_t + SADL regularizer',
    codeSolveJepa: 'HSV mask + minAreaRect + 3-point ink lookup',
  },
  {
    dimension: 'Size / Model',
    intactZero: '~18M parameter neural policy',
    codeSolveJepa: '4,918 bytes Python (zero neural weights)',
  },
  {
    dimension: 'Training Data',
    intactZero: '500–1,000 sim trajectories per task',
    codeSolveJepa: '0 demonstrations · 0 training loops',
  },
  {
    dimension: 'Control Loop',
    intactZero: 'Closed-loop search-free chunk (~4 ms)',
    codeSolveJepa: 'Open-loop smoothstep (polling in Recovery)',
  },
  {
    dimension: 'Failure Mode',
    intactZero: 'Encoder collapse if SADL disabled',
    codeSolveJepa: 'Low saturation (S<180), tilt, real clutter',
  },
  {
    dimension: 'Hardware Transfer',
    intactZero: 'Zero-shot sim-to-real on AgileX PiPER',
    codeSolveJepa: 'Sim only (author warns: do not run on HW)',
  },
];

export function CodeSolveJepaDemo({ onSwitchToIntactZero }: CodeSolveJepaDemoProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const simRef = useRef<CodeSolveJepaSimulator | null>(null);

  const [options, setOptions] = useState<CodeSolveOptions>({
    task: 'jepa',
    seed: MANIFEST_SEEDS[0].seed,
    stress: true,
    sameColor: false,
    enableCalibration: true,
    saturationScale: 1.0,
    extraCamShiftPx: 0,
    simSpeed: 1.2,
    paused: false,
  });
  const [viewMode, setViewMode] = useState<CodeSolveViewMode>('overlay');
  const [showSource, setShowSource] = useState(false);
  const [snapshot, setSnapshot] = useState<CodeSolveSnapshot | null>(null);

  // Initialize simulator once
  useEffect(() => {
    const sim = new CodeSolveJepaSimulator(options);
    simRef.current = sim;
    setSnapshot(sim.getSnapshot());

    let frameId = 0;
    let lastTs = performance.now();
    let accumFrames = 0;
    let lastSnapMs = 0;

    const tick = (ts: number) => {
      const dt = Math.min(0.08, Math.max(0.001, (ts - lastTs) / 1000));
      lastTs = ts;

      const cur = simRef.current;
      if (cur) {
        accumFrames += dt * 50 * latestSpeedRef.current;
        const steps = Math.floor(accumFrames);
        if (steps > 0) {
          accumFrames -= steps;
          cur.step(Math.min(steps, 6));
        }
        if (canvasRef.current) {
          cur.renderToCanvas(canvasRef.current, latestViewModeRef.current);
        }
        if (ts - lastSnapMs >= 75) {
          lastSnapMs = ts;
          setSnapshot(cur.getSnapshot());
        }
      }
      frameId = requestAnimationFrame(tick);
    };

    frameId = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(frameId);
      simRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const latestSpeedRef = useRef(options.simSpeed);
  latestSpeedRef.current = options.simSpeed;
  const latestViewModeRef = useRef(viewMode);
  latestViewModeRef.current = viewMode;

  // Sync option updates into simulator without remounting loop
  useEffect(() => {
    simRef.current?.updateOptions(options);
    setSnapshot(simRef.current?.getSnapshot() ?? null);
  }, [options]);

  const handleReset = () => {
    simRef.current?.reset(options);
    setSnapshot(simRef.current?.getSnapshot() ?? null);
  };

  const handleRandomSeed = () => {
    const nextSeed = Math.floor(1_000_000_000 + Math.random() * 999_999_999);
    setOptions((prev) => ({ ...prev, seed: nextSeed }));
  };

  const statusText =
    snapshot?.status === 'passed'
      ? 'Passed'
      : snapshot?.status === 'failed'
        ? 'Failed'
        : 'Running';

  const statusColor =
    snapshot?.status === 'passed'
      ? 'text-emerald-400'
      : snapshot?.status === 'failed'
        ? 'text-red-400'
        : 'text-blue-400';

  const liftThresholdMm =
    options.task === 'marker' ? 120 : options.task === 'airpods' ? 60 : 35;

  return (
    <div className="fixed inset-0 pt-14 overflow-y-auto bg-[#0b0e14] text-slate-100">
      <div className="mx-auto max-w-[1380px] px-5 pb-10 pt-3 flex flex-col gap-5">
        {/* Top Context Row */}
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-3 border-b border-slate-800/90 pb-3.5">
          <div className="space-y-1">
            <h2 className="text-xl font-semibold tracking-tight text-white">
              code-solve-jepa — Classical CV &amp; Heuristic Port
            </h2>
            <p className="text-xs text-slate-400 max-w-3xl leading-relaxed">
              Live browser TypeScript port of{' '}
              <span className="font-mono text-slate-300">policy.py</span> +{' '}
              <span className="font-mono text-slate-300">calibrate.py</span> running directly on
              600×400 overhead RGB pixels (HSV segmentation, rotating-calipers{' '}
              <span className="font-mono text-slate-300">minAreaRect</span>, 3-point stroke lookup,
              smoothstep Cartesian servos). Zero neural networks, zero training.
            </p>
          </div>
          <div className="flex items-center gap-4 text-xs shrink-0">
            <a
              href="https://github.com/gaoypeng/gaoypeng.github.io/tree/main/code-solve-jepa"
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1.5 text-slate-300 hover:text-white underline-offset-4 hover:underline whitespace-nowrap"
            >
              <span>GitHub Source</span>
              <ExternalLink className="w-3.5 h-3.5" aria-hidden="true" />
            </a>
            <button
              type="button"
              onClick={onSwitchToIntactZero}
              className="px-3 py-1.5 rounded-lg border border-blue-500/70 bg-blue-600/15 text-blue-200 hover:bg-blue-600/25 hover:text-white font-medium transition-colors whitespace-nowrap"
            >
              Compare in 3D INTACT-Zero
            </button>
          </div>
        </div>

        {/* Main 2-Column Workspace */}
        <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,1.45fr)_minmax(340px,1fr)] gap-5 items-start">
          {/* LEFT: Live 600x400 Overhead RGB Camera + CV Overlay */}
          <div className="flex flex-col gap-3">
            {/* Task Selector Bar */}
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-1 rounded-lg bg-[#111621] p-1 border border-slate-800">
                {TASKS.map((t) => (
                  <button
                    key={t.id}
                    type="button"
                    onClick={() => setOptions((prev) => ({ ...prev, task: t.id }))}
                    className={`px-3 py-1.5 rounded-md text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                      options.task === t.id
                        ? 'bg-blue-600 text-white'
                        : 'text-slate-400 hover:text-slate-100'
                    }`}
                  >
                    {t.label}
                  </button>
                ))}
              </div>

              {/* Camera Layer View Toggle */}
              <div className="flex items-center gap-1 rounded-lg bg-[#111621] p-1 border border-slate-800">
                {(
                  [
                    { id: 'overlay', label: 'CV Overlay' },
                    { id: 'hsv-mask', label: 'HSV Mask' },
                    { id: 'rgb', label: 'Raw RGB' },
                  ] as Array<{ id: CodeSolveViewMode; label: string }>
                ).map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => setViewMode(m.id)}
                    className={`px-2.5 py-1 rounded-md text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                      viewMode === m.id
                        ? 'bg-slate-200 text-slate-950'
                        : 'text-slate-400 hover:text-white'
                    }`}
                  >
                    {m.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Canvas Card */}
            <div className="rounded-xl border border-slate-800 bg-[#0d1118] overflow-hidden">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-3.5 py-2 text-xs font-mono tabular-nums text-slate-400">
                <div className="flex items-center gap-2.5">
                  <span className="text-slate-200 font-medium">600×400 Overhead Camera</span>
                  <span aria-hidden="true">·</span>
                  <span>Seed {options.seed}</span>
                  <span aria-hidden="true">·</span>
                  <span>Obs {snapshot?.observations ?? 0}</span>
                  <span aria-hidden="true">·</span>
                  <span>Frame {snapshot?.frame ?? 0}</span>
                </div>
                <span className={`font-medium ${statusColor}`}>
                  {statusText} · {snapshot?.phaseLabel ?? 'Ready'}
                </span>
              </div>

              <div className="relative w-full bg-[#090c12]">
                <canvas
                  ref={canvasRef}
                  width={IMG_W}
                  height={IMG_H}
                  className="w-full h-auto block aspect-[3/2]"
                  aria-label="Live overhead RGB camera running ported code-solve-jepa computer vision policy"
                />
              </div>

              {/* Gripper Z Elevation Strip (shows lifts above pass threshold) */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 border-t border-slate-800 px-3.5 py-2.5 text-xs">
                {[
                  { label: 'Left Stage (tool0)', arm: snapshot?.leftArm },
                  { label: 'Right Stage (tool1)', arm: snapshot?.rightArm },
                ].map(({ label, arm }) => {
                  const z = arm?.z ?? 165;
                  const pct = Math.max(0, Math.min(100, (z / 210) * 100));
                  return (
                    <div key={label} className="space-y-1">
                      <div className="flex justify-between font-mono tabular-nums text-[11px]">
                        <span className="text-slate-400">{label}</span>
                        <span className="text-slate-200">
                          ({(arm?.x ?? 0).toFixed(0)}, {(arm?.y ?? 0).toFixed(0)},{' '}
                          <strong className="text-blue-400 font-medium">{z.toFixed(0)} mm</strong>) ·
                          jaw {(arm?.f ?? 40).toFixed(0)}
                        </span>
                      </div>
                      <div className="relative h-1.5 w-full rounded-full bg-slate-800 overflow-hidden">
                        <div
                          className="h-full bg-blue-500 transition-all duration-75"
                          style={{ width: `${pct}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Playback & Live Stress Bar */}
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-[#0d1118] px-4 py-3">
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={() => setOptions((prev) => ({ ...prev, paused: !prev.paused }))}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-[#141a24] border border-slate-700 text-slate-100 hover:border-slate-500 whitespace-nowrap"
                >
                  {options.paused ? (
                    <>
                      <Play className="w-3.5 h-3.5" aria-hidden="true" />
                      <span>Resume</span>
                    </>
                  ) : (
                    <>
                      <Pause className="w-3.5 h-3.5" aria-hidden="true" />
                      <span>Pause</span>
                    </>
                  )}
                </button>
                <button
                  type="button"
                  onClick={handleReset}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-[#141a24] border border-slate-700 text-slate-100 hover:border-slate-500 whitespace-nowrap"
                >
                  <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Replay</span>
                </button>
                <button
                  type="button"
                  onClick={handleRandomSeed}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-[#141a24] border border-slate-700 text-slate-100 hover:border-slate-500 whitespace-nowrap"
                >
                  <Shuffle className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>New Seed</span>
                </button>
                {options.task === 'tracking' && (
                  <button
                    type="button"
                    onClick={() => simRef.current?.triggerPushJ()}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-amber-500/15 border border-amber-500/50 text-amber-200 hover:bg-amber-500/25 whitespace-nowrap"
                  >
                    <Zap className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>Push J</span>
                  </button>
                )}
              </div>

              <label className="flex items-center gap-2.5 text-xs min-w-[165px]">
                <span className="text-slate-400 whitespace-nowrap">Speed</span>
                <input
                  type="range"
                  min={0.5}
                  max={3.0}
                  step={0.1}
                  value={options.simSpeed}
                  onChange={(e) =>
                    setOptions((prev) => ({ ...prev, simSpeed: parseFloat(e.target.value) }))
                  }
                  className="lab-slider flex-1"
                />
                <span className="font-mono tabular-nums text-slate-200 w-9 text-right">
                  {options.simSpeed.toFixed(1)}×
                </span>
              </label>
            </div>

            {/* Event Log & Legend */}
            <div className="rounded-xl border border-slate-800 bg-[#0d1118] px-4 py-3 space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="font-medium text-slate-200">
                  Vision &amp; Execution Log
                </span>
                <span className="text-slate-400 font-mono text-[11px]">
                  Lift target &gt; {liftThresholdMm} mm · Green dot = ink hit · Red dot = ink miss
                </span>
              </div>
              {snapshot?.errorText && (
                <div className="text-xs text-red-300 font-mono border border-red-500/40 bg-red-950/30 rounded-md px-3 py-1.5">
                  {snapshot.errorText}
                </div>
              )}
              <ul className="space-y-1 text-xs font-mono text-slate-400">
                {(snapshot?.eventsLog ?? []).map((line, idx) => (
                  <li key={`${idx}-${line}`} className={idx === 0 ? 'text-slate-200' : ''}>
                    {line}
                  </li>
                ))}
              </ul>
            </div>
          </div>

          {/* RIGHT: Calibration Readout, Stress Lab & INTACT-Zero Comparison */}
          <div className="flex flex-col gap-4">
            {/* 1. Live Vision / Calibration Telemetry */}
            <div className="rounded-xl border border-slate-800 bg-[#0d1118] p-4 space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-semibold text-white">Live CV &amp; Calibration Readout</h3>
                <span className="font-mono text-[11px] tabular-nums text-slate-400">
                  {snapshot?.detectedCount ?? 0} blobs · {((snapshot?.maskPixelRatio ?? 0) * 100).toFixed(1)}% mask
                </span>
              </div>

              <div className="grid grid-cols-2 gap-x-4 gap-y-2 text-xs font-mono tabular-nums border-t border-slate-800/80 pt-3">
                <div>
                  <div className="text-slate-400 font-sans text-[11px]">Planar Error</div>
                  <div
                    className={`text-sm font-medium ${
                      (snapshot?.maxPlanarErrMm ?? 0) > (options.task === 'marker' ? 8 : 5)
                        ? 'text-red-400'
                        : 'text-slate-100'
                    }`}
                  >
                    {(snapshot?.maxPlanarErrMm ?? 0).toFixed(2)} mm
                  </div>
                </div>
                <div>
                  <div className="text-slate-400 font-sans text-[11px]">Angle / Lid Error</div>
                  <div
                    className={`text-sm font-medium ${
                      (snapshot?.maxAngleErrDeg ?? 0) > (options.task === 'airpods' ? 4 : 5)
                        ? 'text-red-400'
                        : 'text-slate-100'
                    }`}
                  >
                    {(snapshot?.maxAngleErrDeg ?? 0).toFixed(2)}°
                  </div>
                </div>
                <div>
                  <div className="text-slate-400 font-sans text-[11px]">Peak Height (Z)</div>
                  <div className="text-slate-200">{(snapshot?.maxHeightMm ?? 0).toFixed(1)} mm</div>
                </div>
                <div>
                  <div className="text-slate-400 font-sans text-[11px]">Recovered Shift</div>
                  <div className="text-slate-200">
                    ({(snapshot?.recoveredShift[0] ?? 0).toFixed(1)},{' '}
                    {(snapshot?.recoveredShift[1] ?? 0).toFixed(1)}) px
                  </div>
                </div>
                <div className="col-span-2">
                  <div className="text-slate-400 font-sans text-[11px]">
                    Recovered RGB Gain (<span className="font-mono">calibrate.py</span>)
                  </div>
                  <div className="text-slate-200">
                    [{snapshot?.recoveredGain.map((g) => g.toFixed(2)).join(', ') ?? '1.00, 1.00, 1.00'}]
                  </div>
                </div>
              </div>
            </div>

            {/* 2. Seed & "Break the Heuristic" Stress Controls */}
            <div className="rounded-xl border border-slate-800 bg-[#0d1118] p-4 space-y-3.5">
              <h3 className="text-sm font-semibold text-white">Manifest Seeds &amp; Stress Lab</h3>

              <div className="flex flex-wrap items-center gap-1.5">
                {MANIFEST_SEEDS.map((ms) => (
                  <button
                    key={ms.seed}
                    type="button"
                    onClick={() => setOptions((prev) => ({ ...prev, seed: ms.seed }))}
                    className={`px-2 py-1 rounded-md text-[11px] font-mono border transition-colors whitespace-nowrap ${
                      options.seed === ms.seed
                        ? 'bg-slate-200 text-slate-950 border-slate-200'
                        : 'bg-[#141a24] text-slate-300 border-slate-800 hover:border-slate-600'
                    }`}
                  >
                    {ms.note}
                  </button>
                ))}
              </div>

              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() =>
                    setOptions((prev) => ({ ...prev, sameColor: !prev.sameColor }))
                  }
                  className={`px-2.5 py-1.5 rounded-lg text-xs font-medium border transition-colors whitespace-nowrap ${
                    options.sameColor
                      ? 'bg-purple-600/20 border-purple-500 text-purple-200'
                      : 'bg-[#141a24] border-slate-800 text-slate-300 hover:text-white'
                  }`}
                >
                  Same-Color Purple (same_color.py)
                </button>
                <button
                  type="button"
                  onClick={() =>
                    setOptions((prev) => ({
                      ...prev,
                      enableCalibration: !prev.enableCalibration,
                    }))
                  }
                  className={`px-2.5 py-1.5 rounded-lg text-xs font-medium border transition-colors whitespace-nowrap ${
                    options.enableCalibration
                      ? 'bg-blue-600/20 border-blue-500 text-blue-100'
                      : 'bg-[#141a24] border-slate-800 text-slate-400 hover:text-white'
                  }`}
                >
                  calibrate.py {options.enableCalibration ? 'On' : 'Off'}
                </button>
              </div>

              <div className="space-y-3 border-t border-slate-800/80 pt-3">
                <label className="flex flex-col gap-1">
                  <div className="flex justify-between text-xs">
                    <span className="text-slate-300">
                      Object Saturation (breaks <span className="font-mono">S≥180</span> below ~0.75)
                    </span>
                    <span
                      className={`font-mono tabular-nums ${
                        options.saturationScale < 0.78 ? 'text-red-400' : 'text-slate-200'
                      }`}
                    >
                      {Math.round(options.saturationScale * 100)}%
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.35}
                    max={1.0}
                    step={0.05}
                    value={options.saturationScale}
                    onChange={(e) =>
                      setOptions((prev) => ({
                        ...prev,
                        saturationScale: parseFloat(e.target.value),
                      }))
                    }
                    className="lab-slider w-full"
                  />
                </label>

                <label className="flex flex-col gap-1">
                  <div className="flex justify-between text-xs">
                    <span className="text-slate-300">Extra Camera Shift</span>
                    <span className="font-mono tabular-nums text-slate-200">
                      {options.extraCamShiftPx > 0 ? '+' : ''}
                      {options.extraCamShiftPx.toFixed(0)} px
                    </span>
                  </div>
                  <input
                    type="range"
                    min={-14}
                    max={14}
                    step={1}
                    value={options.extraCamShiftPx}
                    onChange={(e) =>
                      setOptions((prev) => ({
                        ...prev,
                        extraCamShiftPx: parseFloat(e.target.value),
                      }))
                    }
                    className="lab-slider w-full"
                  />
                </label>
              </div>
            </div>

            {/* 3. Published Held-Out Results */}
            <div className="rounded-xl border border-slate-800 bg-[#0d1118] p-4 space-y-2.5">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-semibold text-white">Published Held-Out Results</h3>
                <span className="font-mono text-xs tabular-nums text-emerald-400 font-medium">
                  499 / 500
                </span>
              </div>
              <table className="w-full text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400 text-left">
                    <th className="py-1 font-medium">Task</th>
                    <th className="py-1 font-medium text-right">Dev</th>
                    <th className="py-1 font-medium text-right">Test</th>
                    <th className="py-1 font-medium text-right">P95 err</th>
                  </tr>
                </thead>
                <tbody className="font-mono tabular-nums divide-y divide-slate-800/60">
                  {PUBLISHED_BENCHMARKS.map((row) => (
                    <tr
                      key={row.task}
                      className={options.task === row.task ? 'text-white' : 'text-slate-300'}
                    >
                      <td className="py-1.5 font-sans">{row.label}</td>
                      <td className="py-1.5 text-right text-slate-400">{row.dev}</td>
                      <td
                        className={`py-1.5 text-right ${
                          row.test === '99/100' ? 'text-amber-400' : 'text-emerald-400'
                        }`}
                      >
                        {row.test}
                      </td>
                      <td className="py-1.5 text-right text-slate-300">{row.p95Mm}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>

        {/* Bottom Section: Objective Side-by-Side Comparison + Key Python Excerpt */}
        <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,1.4fr)_minmax(340px,1fr)] gap-5">
          <div className="rounded-xl border border-slate-800 bg-[#0d1118] p-4 overflow-x-auto">
            <h3 className="text-sm font-semibold text-white mb-3">
              Comparison: INTACT-Zero (JEPA + SADL) vs. code-solve-jepa
            </h3>
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400 text-left">
                  <th className="py-2 pr-3 font-medium">Dimension</th>
                  <th className="py-2 pr-3 font-medium text-blue-300">INTACT-Zero (JEPA + SADL)</th>
                  <th className="py-2 font-medium text-slate-200">code-solve-jepa (policy.py)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {COMPARISON_ROWS.map((row) => (
                  <tr key={row.dimension}>
                    <td className="py-2 pr-3 text-slate-400 whitespace-nowrap">{row.dimension}</td>
                    <td className="py-2 pr-3 text-slate-200">{row.intactZero}</td>
                    <td className="py-2 text-slate-300">{row.codeSolveJepa}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="rounded-xl border border-slate-800 bg-[#0d1118] p-4 flex flex-col gap-3">
            <button
              type="button"
              onClick={() => setShowSource((v) => !v)}
              className="flex items-center justify-between text-sm font-semibold text-white text-left"
            >
              <span>Core Python Logic (Ported 1:1)</span>
              {showSource ? (
                <ChevronUp className="w-4 h-4 text-slate-400" aria-hidden="true" />
              ) : (
                <ChevronDown className="w-4 h-4 text-slate-400" aria-hidden="true" />
              )}
            </button>
            <p className="text-xs text-slate-400 leading-relaxed">
              The entire controller fits in 4,918 bytes across{' '}
              <span className="font-mono text-slate-300">policy.py</span> and{' '}
              <span className="font-mono text-slate-300">calibrate.py</span>. Toggle{' '}
              <strong>Same-Color Purple</strong> to confirm it uses shape &amp; 3 stroke probes
              rather than color lookup, then lower <strong>Object Saturation</strong> to observe
              its hard <span className="font-mono text-slate-300">S≥180</span> assumption fail.
            </p>
            {showSource && (
              <pre className="rounded-lg border border-slate-800 bg-[#070a0f] p-3 text-[11px] leading-relaxed font-mono text-slate-300 overflow-x-auto">
                <code>{PYTHON_EXCERPT}</code>
              </pre>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
