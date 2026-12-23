import { useCallback, useEffect, useRef, useState } from 'react';
import { ExternalLink } from 'lucide-react';
import { ControlDock } from './components/ControlDock';
import type { CameraPreset, SimConfig, SimTelemetry } from './sim/types';
import { WorkbenchScene } from './sim/workbenchScene';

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

  // Push config updates into Three.js scene without re-mounting WebGL
  useEffect(() => {
    sceneRef.current?.updateConfig(config);
  }, [config]);

  // Keyboard shortcuts: H toggles bottom controls, Space pauses/resumes, D disturbs object
  useEffect(() => {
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
  }, []);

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

  return (
    <main className="relative w-screen h-screen overflow-hidden bg-[#0b0e14] text-slate-100 select-none">
      {/* Isolated Full-Viewport WebGL Canvas Container */}
      <div
        ref={canvasMountRef}
        className="fixed inset-0 w-full h-full cursor-grab active:cursor-grabbing"
        aria-label="Interactive 3D Dual-Arm PiPER Robotic Workbench"
      />

      {/* Graceful WebGL Fallback */}
      {webglError && (
        <div className="fixed inset-0 z-30 flex items-center justify-center bg-[#0b0e14] p-6">
          <div className="max-w-md rounded-xl border border-slate-800 bg-[#121722] p-6 text-center space-y-2">
            <h2 className="text-lg font-semibold text-white">WebGL Viewport Unavailable</h2>
            <p className="text-sm text-slate-400">{webglError}</p>
          </div>
        </div>
      )}

      {/* Minimal Top Overlay Bar (Unobtrusive, 100% Clear Center Viewport) */}
      <header className="fixed top-0 left-0 right-0 z-10 pointer-events-none flex items-start justify-between gap-6 px-5 py-4">
        <div className="pointer-events-auto flex flex-col gap-0.5">
          <h1 className="text-lg font-semibold tracking-tight text-white whitespace-nowrap">
            INTACT-Zero
          </h1>
          <p className="text-xs text-slate-400 whitespace-nowrap">
            JEPA World Model · SADL Regularization · Dual-Arm PiPER
          </p>
        </div>

        <div className="pointer-events-auto flex items-center gap-4 text-xs text-slate-400">
          <span className="hidden md:inline whitespace-nowrap">
            Click bench to set goal · Drag to orbit · H to hide HUD
          </span>
          <a
            href="https://roboparty.github.io/INTACT-Zero/"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1.5 text-slate-300 hover:text-white transition-colors whitespace-nowrap shrink-0 underline-offset-4 hover:underline"
          >
            <span>INTACT-Zero Paper</span>
            <ExternalLink className="w-3.5 h-3.5" aria-hidden="true" />
          </a>
        </div>
      </header>

      {/* Transient Non-Blocking Goal Update / Collapse Notice (Top Center) */}
      {(goalFeedback || telemetry.collapseRatio > 0.55 || telemetry.disturbanceActive) && (
        <div className="fixed top-14 left-1/2 -translate-x-1/2 z-10 pointer-events-none">
          <div
            className={`px-3.5 py-1.5 rounded-md border text-xs font-medium whitespace-nowrap ${
              telemetry.collapseRatio > 0.55
                ? 'bg-[#1c0f14]/95 border-red-500/60 text-red-200'
                : telemetry.disturbanceActive
                  ? 'bg-[#1c160b]/95 border-amber-500/60 text-amber-200'
                  : 'bg-[#0f172a]/95 border-blue-500/50 text-blue-100'
            }`}
          >
            {telemetry.collapseRatio > 0.55
              ? 'SADL Disabled — Encoder Rank Collapsing (Latent Drift Active)'
              : telemetry.disturbanceActive
                ? 'Object Disturbed — Closed-Loop Re-Planning Active'
                : goalFeedback}
          </div>
        </div>
      )}

      {/* Unified Collapsible Bottom Control Dock */}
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
    </main>
  );
}
