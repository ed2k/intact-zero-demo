import { useCallback, useEffect, useRef, useState } from 'react';
import { ExternalLink } from 'lucide-react';
import { CameraFeedsPanel } from './components/CameraFeedsPanel';
import { CodeSolveJepaDemo } from './components/CodeSolveJepaDemo';
import { ControlDock } from './components/ControlDock';
import type { CameraPreset, SimConfig, SimTelemetry } from './sim/types';
import { WorkbenchScene } from './sim/workbenchScene';

type DemoView = 'intact-zero' | 'code-solve-jepa';

const INITIAL_CONFIG: SimConfig = {
  policyMode: 'intact-sadl',
  taskId: 'block-stack',
  domainMode: 'sim',
  paused: false,
  simSpeed: 1.0,
  sadlWeight: 1.0,
  supplyThresholdTau: 0.9,
  showActionChunk: true,
  showGoalGhost: true,
  showCameraFrustum: true,
  showCameraFeeds: true,
};

const INITIAL_TELEMETRY: SimTelemetry = {
  policyMode: 'intact-sadl',
  taskId: 'block-stack',
  domainMode: 'sim',
  phaseLabel: 'Approach Object',
  cycleCount: 0,
  successCount: 0,
  attemptCount: 0,
  inferenceLatencyMs: 4.1,
  latentDistance: 1.24,
  effectiveRank: 14.6,
  maxRank: 16,
  encoderSupply: 0.94,
  projectorDemand: 0.98,
  sadlLoss: 0.0,
  collapseRatio: 0.04,
  singularValues: Array.from({ length: 16 }, (_, i) => Math.max(0.25, 1 - i * 0.042)),
  latentTrail: [],
  goalLatent2D: { x: 0.42, y: 0.28 },
  predictedLatent2D: { x: 0.14, y: 0.1 },
  disturbanceActive: false,
};

export default function App() {
  const canvasMountRef = useRef<HTMLDivElement | null>(null);
  const sceneRef = useRef<WorkbenchScene | null>(null);
  const sensorCanvasesRef = useRef<{
    overhead: HTMLCanvasElement | null;
    leftWrist: HTMLCanvasElement | null;
    rightWrist: HTMLCanvasElement | null;
  }>({ overhead: null, leftWrist: null, rightWrist: null });

  const [activeView, setActiveView] = useState<DemoView>('intact-zero');
  const [config, setConfig] = useState<SimConfig>(INITIAL_CONFIG);
  const [telemetry, setTelemetry] = useState<SimTelemetry>(INITIAL_TELEMETRY);
  const [dockCollapsed, setDockCollapsed] = useState(false);
  const [goalFeedback, setGoalFeedback] = useState<string | null>(null);
  const [webglError, setWebglError] = useState<string | null>(null);

  // Mount Three.js scene strictly once inside isolated ref container
  useEffect(() => {
    const mountEl = canvasMountRef.current;
    if (!mountEl) return;

    let feedbackTimer = 0;

    try {
      const scene = new WorkbenchScene(
        mountEl,
        INITIAL_CONFIG,
        (nextTelemetry) => {
          setTelemetry(nextTelemetry);
        },
        (pos) => {
          setGoalFeedback(
            `Goal pose updated (${(pos.x * 100).toFixed(0)} cm, ${(pos.z * 100).toFixed(0)} cm)`
          );
          window.clearTimeout(feedbackTimer);
          feedbackTimer = window.setTimeout(() => setGoalFeedback(null), 2000);
        }
      );
      sceneRef.current = scene;
      const bound = sensorCanvasesRef.current;
      scene.setSensorCanvases(bound.overhead, bound.leftWrist, bound.rightWrist);
    } catch (err) {
      setWebglError(
        err instanceof Error
          ? err.message
          : 'WebGL 3D context could not be initialized in this browser.'
      );
    }

    return () => {
      window.clearTimeout(feedbackTimer);
      sceneRef.current?.dispose();
      sceneRef.current = null;
    };
  }, []);

  // Push config updates into Three.js scene without re-mounting WebGL (auto-pause when hidden)
  useEffect(() => {
    sceneRef.current?.updateConfig({
      ...config,
      paused: config.paused || activeView !== 'intact-zero',
    });
  }, [config, activeView]);

  // Keyboard shortcuts: H toggles bottom controls, Space pauses/resumes, D disturbs object
  useEffect(() => {
    if (activeView !== 'intact-zero') return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      if (e.key === 'h' || e.key === 'H') {
        setDockCollapsed((prev) => !prev);
      } else if (e.code === 'Space') {
        e.preventDefault();
        setConfig((prev) => ({ ...prev, paused: !prev.paused }));
      } else if (e.key === 'd' || e.key === 'D') {
        sceneRef.current?.triggerDisturbance();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [activeView]);

  const handleUpdateConfig = useCallback((partial: Partial<SimConfig>) => {
    setConfig((prev) => {
      const next = { ...prev, ...partial };
      // Synchronize SADL weight cleanly when toggling policy modes directly
      if (partial.policyMode === 'jepa-no-sadl' && partial.sadlWeight === undefined) {
        next.sadlWeight = 0.0;
      } else if (
        (partial.policyMode === 'intact-sadl' || partial.policyMode === 'jepa-cem') &&
        prev.sadlWeight < 0.1 &&
        partial.sadlWeight === undefined
      ) {
        next.sadlWeight = 1.0;
      }
      return next;
    });
  }, []);

  const handleSelectCamera = useCallback((preset: CameraPreset) => {
    sceneRef.current?.setCameraPreset(preset);
  }, []);

  const handleDisturb = useCallback(() => {
    sceneRef.current?.triggerDisturbance();
  }, []);

  const handleReset = useCallback(() => {
    sceneRef.current?.resetEpisode();
  }, []);

  const handleBindSensorCanvases = useCallback(
    (
      overhead: HTMLCanvasElement | null,
      leftWrist: HTMLCanvasElement | null,
      rightWrist: HTMLCanvasElement | null
    ) => {
      sensorCanvasesRef.current = { overhead, leftWrist, rightWrist };
      sceneRef.current?.setSensorCanvases(overhead, leftWrist, rightWrist);
    },
    []
  );

  const is3dActive = activeView === 'intact-zero';

  return (
    <main className="relative w-screen h-screen overflow-hidden bg-[#0b0e14] text-slate-100 select-none">
      {/* Isolated Full-Viewport WebGL Canvas Container (kept alive for instant switching) */}
      <div
        ref={canvasMountRef}
        className={`fixed inset-0 w-full h-full cursor-grab active:cursor-grabbing ${
          is3dActive ? 'block' : 'invisible pointer-events-none'
        }`}
        aria-label="Interactive 3D Dual-Arm PiPER Robotic Workbench"
      />

      {/* Graceful WebGL Fallback */}
      {is3dActive && webglError && (
        <div className="fixed inset-0 z-30 flex items-center justify-center bg-[#0b0e14] p-6">
          <div className="max-w-md rounded-xl border border-slate-800 bg-[#121722] p-6 text-center space-y-2">
            <h2 className="text-lg font-semibold text-white">WebGL Viewport Unavailable</h2>
            <p className="text-sm text-slate-400">{webglError}</p>
          </div>
        </div>
      )}

      {/* Minimal Top Overlay Bar */}
      <header className="fixed top-0 left-0 right-0 z-30 pointer-events-none flex items-center justify-between gap-6 px-5 py-3 bg-[#0b0e14]/90 border-b border-slate-800/70">
        <div className="pointer-events-auto flex items-center gap-6">
          <h1 className="text-base font-semibold tracking-tight text-white whitespace-nowrap shrink-0">
            INTACT-Zero
          </h1>

          {/* Functional Segmented Demo Switcher */}
          <nav
            className="flex items-center gap-1 rounded-lg bg-[#141a24] p-0.5 border border-slate-800"
            aria-label="Demo architecture comparison"
          >
            <button
              type="button"
              onClick={() => setActiveView('intact-zero')}
              className={`px-3 py-1 rounded-md text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                is3dActive
                  ? 'bg-blue-600 text-white'
                  : 'text-slate-400 hover:text-slate-100'
              }`}
            >
              3D JEPA + SADL
            </button>
            <button
              type="button"
              onClick={() => setActiveView('code-solve-jepa')}
              className={`px-3 py-1 rounded-md text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                !is3dActive
                  ? 'bg-blue-600 text-white'
                  : 'text-slate-400 hover:text-slate-100'
              }`}
            >
              code-solve-jepa (Compare)
            </button>
          </nav>
        </div>

        <div className="pointer-events-auto flex items-center gap-4 text-xs text-slate-400">
          {is3dActive && (
            <span className="hidden lg:inline whitespace-nowrap">
              Click bench to set goal · Drag to orbit · H to hide HUD
            </span>
          )}
          <a
            href={
              is3dActive
                ? 'https://roboparty.github.io/INTACT-Zero/'
                : 'https://github.com/gaoypeng/gaoypeng.github.io/tree/main/code-solve-jepa'
            }
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1.5 text-slate-300 hover:text-white transition-colors whitespace-nowrap shrink-0 underline-offset-4 hover:underline"
          >
            <span>{is3dActive ? 'INTACT-Zero Paper' : 'code-solve-jepa Repo'}</span>
            <ExternalLink className="w-3.5 h-3.5" aria-hidden="true" />
          </a>
        </div>
      </header>

      {/* Ported code-solve-jepa Comparison View */}
      {!is3dActive && (
        <CodeSolveJepaDemo onSwitchToIntactZero={() => setActiveView('intact-zero')} />
      )}

      {/* Transient Non-Blocking Goal Update / Collapse Notice (Top Left below bar) */}
      {is3dActive && (goalFeedback || telemetry.collapseRatio > 0.55 || telemetry.disturbanceActive) && (
        <div className="fixed top-16 left-5 z-10 pointer-events-none">
          <div
            className={`px-3 py-1.5 rounded-md border text-xs font-medium whitespace-nowrap ${
              telemetry.collapseRatio > 0.55
                ? 'bg-[#1c0f14]/95 border-red-500/60 text-red-200'
                : telemetry.disturbanceActive
                  ? 'bg-[#1c160b]/95 border-amber-500/60 text-amber-200'
                  : 'bg-[#0f172a]/95 border-blue-500/50 text-blue-100'
            }`}
          >
            {telemetry.collapseRatio > 0.55
              ? 'SADL Disabled — Encoder Rank Collapsing'
              : telemetry.disturbanceActive
                ? 'Object Disturbed — Re-Planning Active'
                : goalFeedback}
          </div>
        </div>
      )}

      {/* Live 3-Camera Multi-View Policy Input Strip (Overhead + Left/Right Wrist) */}
      <CameraFeedsPanel
        visible={is3dActive && config.showCameraFeeds && !dockCollapsed}
        isCollapsedRep={telemetry.collapseRatio > 0.55}
        domainLabel={config.domainMode === 'sim' ? 'Sim' : 'Real'}
        onBindCanvases={handleBindSensorCanvases}
        onFocusCamera={handleSelectCamera}
      />

      {/* Unified Collapsible Bottom Control Dock */}
      {is3dActive && (
        <ControlDock
          config={config}
          telemetry={telemetry}
          collapsed={dockCollapsed}
          onToggleCollapse={() => setDockCollapsed((c) => !c)}
          onUpdateConfig={handleUpdateConfig}
          onSelectCamera={handleSelectCamera}
          onDisturb={handleDisturb}
          onReset={handleReset}
        />
      )}
    </main>
  );
}
