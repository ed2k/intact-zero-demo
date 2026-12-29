import { useState } from 'react';
import {
  ChevronDown,
  ChevronUp,
  Pause,
  Play,
  RotateCcw,
  Zap,
} from 'lucide-react';
import { getPolicyDisplayName } from '../sim/jepaSadlEngine';
import type {
  CameraPreset,
  DomainMode,
  PolicyMode,
  SimConfig,
  SimTelemetry,
  TaskId,
} from '../sim/types';
import { SadlLatentCanvas } from './SadlLatentCanvas';

type DockTab = 'control' | 'sadl-lab' | 'camera';

interface ControlDockProps {
  config: SimConfig;
  telemetry: SimTelemetry;
  collapsed: boolean;
  onToggleCollapse: () => void;
  onUpdateConfig: (partial: Partial<SimConfig>) => void;
  onSelectCamera: (preset: CameraPreset) => void;
  onDisturb: () => void;
  onReset: () => void;
}

const POLICY_OPTIONS: Array<{ id: PolicyMode; label: string; hint: string }> = [
  { id: 'intact-sadl', label: 'INTACT-Zero + SADL', hint: 'Search-free (~4 ms)' },
  { id: 'jepa-cem', label: 'JEPA + CEM Search', hint: 'Rollout planning (~58 ms)' },
  { id: 'jepa-no-sadl', label: 'JEPA w/o SADL', hint: 'Representation collapse' },
];

const TASK_OPTIONS: Array<{ id: TaskId; label: string }> = [
  { id: 'block-stack', label: 'Block Stacking' },
  { id: 'marker-insert', label: 'Marker Insertion' },
  { id: 'bimanual-cube', label: 'Bimanual Handover' },
];

const CAMERA_OPTIONS: Array<{ id: CameraPreset; label: string }> = [
  { id: 'overview', label: 'Overview' },
  { id: 'front-bench', label: 'Front Bench' },
  { id: 'closeup', label: 'Gripper Close-Up' },
  { id: 'overhead', label: 'Overhead RGB-D' },
];

export function ControlDock({
  config,
  telemetry,
  collapsed,
  onToggleCollapse,
  onUpdateConfig,
  onSelectCamera,
  onDisturb,
  onReset,
}: ControlDockProps) {
  const [activeTab, setActiveTab] = useState<DockTab>('control');
  const isCollapsedRep = telemetry.collapseRatio > 0.45;

  const successRate =
    telemetry.attemptCount > 0
      ? Math.round((telemetry.successCount / telemetry.attemptCount) * 100)
      : 100;

  return (
    <div className="fixed bottom-4 left-1/2 -translate-x-1/2 z-20 w-[min(980px,95vw)] pointer-events-none flex flex-col items-center">
      {/* Collapse / Expand Handle */}
      <button
        type="button"
        onClick={onToggleCollapse}
        className="pointer-events-auto mb-1.5 inline-flex items-center gap-1.5 rounded-md border border-slate-700/70 bg-[#0d1118]/95 px-3 py-1 text-xs font-medium text-slate-300 hover:text-white hover:border-slate-500 transition-colors focus-visible:outline-2 focus-visible:outline-blue-500 whitespace-nowrap shrink-0"
      >
        {collapsed ? (
          <>
            <ChevronUp className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Show Controls</span>
          </>
        ) : (
          <>
            <ChevronDown className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Hide Controls</span>
          </>
        )}
      </button>

      {/* Collapsible Unified Bottom Panel (zero backdrop-blur over WebGL) */}
      <div
        className={`w-full rounded-xl border border-slate-700/70 bg-[#0d1118]/95 shadow-2xl transition-all duration-200 ease-out origin-bottom ${
          collapsed
            ? 'opacity-0 translate-y-6 pointer-events-none max-h-0 overflow-hidden border-transparent'
            : 'opacity-100 translate-y-0 pointer-events-auto'
        }`}
      >
        {/* Top Dock Header: Tabs + Unboxed Tabular Telemetry Summary */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 px-4 py-2.5">
          {/* Functional Tab Bar */}
          <div className="flex items-center gap-1 rounded-lg bg-[#141a24] p-1" role="tablist">
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'control'}
              onClick={() => setActiveTab('control')}
              className={`px-3 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                activeTab === 'control'
                  ? 'bg-blue-600 text-white'
                  : 'text-slate-400 hover:text-slate-100'
              }`}
            >
              Task &amp; Policy
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'sadl-lab'}
              onClick={() => setActiveTab('sadl-lab')}
              className={`px-3 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                activeTab === 'sadl-lab'
                  ? 'bg-blue-600 text-white'
                  : 'text-slate-400 hover:text-slate-100'
              }`}
            >
              JEPA &amp; SADL Lab
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'camera'}
              onClick={() => setActiveTab('camera')}
              className={`px-3 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                activeTab === 'camera'
                  ? 'bg-blue-600 text-white'
                  : 'text-slate-400 hover:text-slate-100'
              }`}
            >
              Camera &amp; Overlays
            </button>
          </div>

          {/* Quiet Unboxed Live Metrics (Zero-Pill, Tabular Numerals) */}
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-slate-400 font-mono tabular-nums">
            <span className="text-slate-200 font-medium">
              {getPolicyDisplayName(telemetry.policyMode)}
            </span>
            <span aria-hidden="true">·</span>
            <span>
              Latency{' '}
              <strong
                className={`font-medium ${
                  telemetry.inferenceLatencyMs > 20 ? 'text-amber-400' : 'text-slate-100'
                }`}
              >
                {telemetry.inferenceLatencyMs.toFixed(1)} ms
              </strong>
            </span>
            <span aria-hidden="true">·</span>
            <span>
              Rank{' '}
              <strong
                className={`font-medium ${
                  isCollapsedRep ? 'text-red-400' : 'text-blue-400'
                }`}
              >
                {telemetry.effectiveRank.toFixed(1)}/{telemetry.maxRank}
              </strong>
            </span>
            <span aria-hidden="true">·</span>
            <span>
              Phase <strong className="font-medium text-slate-200">{telemetry.phaseLabel}</strong>
            </span>
            {telemetry.attemptCount > 0 && (
              <>
                <span aria-hidden="true">·</span>
                <span>
                  Success{' '}
                  <strong
                    className={`font-medium ${
                      successRate < 60 ? 'text-red-400' : 'text-emerald-400'
                    }`}
                  >
                    {telemetry.successCount}/{telemetry.attemptCount} ({successRate}%)
                  </strong>
                </span>
              </>
            )}
          </div>
        </div>

        {/* Tab Body */}
        <div className="p-4">
          {activeTab === 'control' && (
            <div className="flex flex-col gap-3.5">
              {/* Row 1: Policy Architecture Selector */}
              <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
                <div className="flex flex-col gap-1">
                  <span className="text-xs font-medium text-slate-300">
                    World Model &amp; Control Policy
                  </span>
                  <div className="flex flex-wrap items-center gap-1.5">
                    {POLICY_OPTIONS.map((opt) => {
                      const active = config.policyMode === opt.id;
                      const isCollapseBtn = opt.id === 'jepa-no-sadl';
                      return (
                        <button
                          key={opt.id}
                          type="button"
                          onClick={() => onUpdateConfig({ policyMode: opt.id })}
                          className={`px-3 py-1.5 rounded-lg text-xs font-medium border transition-colors whitespace-nowrap shrink-0 ${
                            active
                              ? isCollapseBtn
                                ? 'bg-red-600/20 border-red-500/80 text-red-200'
                                : 'bg-blue-600/20 border-blue-500 text-white'
                              : 'bg-[#141a24] border-slate-800 text-slate-300 hover:border-slate-600 hover:text-white'
                          }`}
                        >
                          <span>{opt.label}</span>
                          <span className="ml-2 text-[11px] font-normal text-slate-400">
                            {opt.hint}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* Sim-to-Real Domain Toggle */}
                <div className="flex flex-col gap-1">
                  <span className="text-xs font-medium text-slate-300">
                    Sim-to-Real Domain
                  </span>
                  <div className="inline-flex items-center gap-1 rounded-lg bg-[#141a24] p-1 border border-slate-800">
                    {(
                      [
                        { id: 'sim', label: 'Simulation' },
                        { id: 'real-zero-shot', label: 'Real Lab (Zero-Shot)' },
                      ] as Array<{ id: DomainMode; label: string }>
                    ).map((d) => (
                      <button
                        key={d.id}
                        type="button"
                        onClick={() => onUpdateConfig({ domainMode: d.id })}
                        className={`px-3 py-1 rounded-md text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                          config.domainMode === d.id
                            ? 'bg-slate-200 text-slate-950'
                            : 'text-slate-400 hover:text-white'
                        }`}
                      >
                        {d.label}
                      </button>
                    ))}
                  </div>
                </div>
              </div>

              {/* Row 2: Manipulation Tasks + Interactive Action Buttons */}
              <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 border-t border-slate-800/80 pt-3">
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="text-xs text-slate-400 mr-1.5">Task</span>
                  {TASK_OPTIONS.map((task) => {
                    const active = config.taskId === task.id;
                    return (
                      <button
                        key={task.id}
                        type="button"
                        onClick={() => onUpdateConfig({ taskId: task.id })}
                        className={`px-3 py-1.5 rounded-lg text-xs font-medium border transition-colors whitespace-nowrap shrink-0 ${
                          active
                            ? 'bg-slate-100 text-slate-950 border-slate-100'
                            : 'bg-[#141a24] text-slate-300 border-slate-800 hover:border-slate-600 hover:text-white'
                        }`}
                      >
                        {task.label}
                      </button>
                    );
                  })}
                </div>

                {/* Live Interactive Actions */}
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={onDisturb}
                    className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-medium bg-amber-500/15 text-amber-300 border border-amber-500/40 hover:bg-amber-500/25 hover:text-amber-200 transition-colors whitespace-nowrap shrink-0"
                  >
                    <Zap className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>Disturb Object</span>
                  </button>

                  <button
                    type="button"
                    onClick={() => onUpdateConfig({ paused: !config.paused })}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-[#141a24] text-slate-200 border border-slate-700 hover:border-slate-500 transition-colors whitespace-nowrap shrink-0"
                  >
                    {config.paused ? (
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
                    onClick={onReset}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-[#141a24] text-slate-200 border border-slate-700 hover:border-slate-500 transition-colors whitespace-nowrap shrink-0"
                  >
                    <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>Reset</span>
                  </button>
                </div>
              </div>
            </div>
          )}

          {activeTab === 'sadl-lab' && (
            <div className="flex flex-col gap-3">
              <SadlLatentCanvas telemetry={telemetry} />

              <div className="grid grid-cols-1 md:grid-cols-3 gap-4 items-center border-t border-slate-800/80 pt-3">
                {/* SADL Weight Slider */}
                <label className="flex flex-col gap-1.5">
                  <div className="flex justify-between text-xs">
                    <span className="text-slate-300">SADL Penalty Weight (λ)</span>
                    <span className="font-mono tabular-nums text-slate-200">
                      {config.sadlWeight.toFixed(2)}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={2}
                    step={0.05}
                    value={config.sadlWeight}
                    onChange={(e) => {
                      const val = parseFloat(e.target.value);
                      onUpdateConfig({
                        sadlWeight: val,
                        policyMode: val < 0.05 ? 'jepa-no-sadl' : config.policyMode === 'jepa-no-sadl' ? 'intact-sadl' : config.policyMode,
                      });
                    }}
                    className="lab-slider w-full"
                  />
                </label>

                {/* Supply-Demand Threshold Tau */}
                <label className="flex flex-col gap-1.5">
                  <div className="flex justify-between text-xs">
                    <span className="text-slate-300">Supply Threshold (τ)</span>
                    <span className="font-mono tabular-nums text-slate-200">
                      {config.supplyThresholdTau.toFixed(2)}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.5}
                    max={1.2}
                    step={0.05}
                    value={config.supplyThresholdTau}
                    onChange={(e) =>
                      onUpdateConfig({ supplyThresholdTau: parseFloat(e.target.value) })
                    }
                    className="lab-slider w-full"
                  />
                </label>

                {/* Quick Collapse Toggle Button */}
                <div className="flex items-center justify-end gap-2">
                  <button
                    type="button"
                    onClick={() =>
                      onUpdateConfig({
                        policyMode:
                          config.policyMode === 'jepa-no-sadl' ? 'intact-sadl' : 'jepa-no-sadl',
                        sadlWeight: config.policyMode === 'jepa-no-sadl' ? 1.0 : 0.0,
                      })
                    }
                    className={`px-3.5 py-2 rounded-lg text-xs font-medium border transition-colors whitespace-nowrap shrink-0 ${
                      config.policyMode === 'jepa-no-sadl'
                        ? 'bg-blue-600 border-blue-500 text-white hover:bg-blue-500'
                        : 'bg-red-600/20 border-red-500/60 text-red-200 hover:bg-red-600/30'
                    }`}
                  >
                    {config.policyMode === 'jepa-no-sadl'
                      ? 'Re-Enable SADL Regularizer'
                      : 'Disable SADL (Trigger Collapse)'}
                  </button>
                </div>
              </div>
            </div>
          )}

          {activeTab === 'camera' && (
            <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
              {/* Camera Presets */}
              <div className="flex flex-col gap-1.5">
                <span className="text-xs font-medium text-slate-300">Camera Presets</span>
                <div className="flex flex-wrap items-center gap-1.5">
                  {CAMERA_OPTIONS.map((cam) => (
                    <button
                      key={cam.id}
                      type="button"
                      onClick={() => onSelectCamera(cam.id)}
                      className="px-3 py-1.5 rounded-lg text-xs font-medium bg-[#141a24] text-slate-200 border border-slate-800 hover:border-slate-500 hover:text-white transition-colors whitespace-nowrap shrink-0"
                    >
                      {cam.label}
                    </button>
                  ))}
                </div>
              </div>

              {/* 3D Overlay Toggles */}
              <div className="flex flex-col gap-1.5">
                <span className="text-xs font-medium text-slate-300">3D Visual Aids</span>
                <div className="flex flex-wrap items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() =>
                      onUpdateConfig({ showActionChunk: !config.showActionChunk })
                    }
                    className={`px-3 py-1.5 rounded-lg text-xs font-medium border transition-colors whitespace-nowrap shrink-0 ${
                      config.showActionChunk
                        ? 'bg-blue-600/20 border-blue-500 text-blue-100'
                        : 'bg-[#141a24] border-slate-800 text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    Action Chunk Path
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      onUpdateConfig({ showGoalGhost: !config.showGoalGhost })
                    }
                    className={`px-3 py-1.5 rounded-lg text-xs font-medium border transition-colors whitespace-nowrap shrink-0 ${
                      config.showGoalGhost
                        ? 'bg-blue-600/20 border-blue-500 text-blue-100'
                        : 'bg-[#141a24] border-slate-800 text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    Goal Pose Ghost
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      onUpdateConfig({ showCameraFrustum: !config.showCameraFrustum })
                    }
                    className={`px-3 py-1.5 rounded-lg text-xs font-medium border transition-colors whitespace-nowrap shrink-0 ${
                      config.showCameraFrustum
                        ? 'bg-blue-600/20 border-blue-500 text-blue-100'
                        : 'bg-[#141a24] border-slate-800 text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    Camera Frustums
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      onUpdateConfig({ showCameraFeeds: !config.showCameraFeeds })
                    }
                    className={`px-3 py-1.5 rounded-lg text-xs font-medium border transition-colors whitespace-nowrap shrink-0 ${
                      config.showCameraFeeds
                        ? 'bg-blue-600/20 border-blue-500 text-blue-100'
                        : 'bg-[#141a24] border-slate-800 text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    3-Camera Feeds
                  </button>
                </div>
              </div>

              {/* Simulation Speed */}
              <label className="flex flex-col gap-1.5 min-w-[160px]">
                <div className="flex justify-between text-xs">
                  <span className="text-slate-300">Time Scale</span>
                  <span className="font-mono tabular-nums text-slate-200">
                    {config.simSpeed.toFixed(1)}×
                  </span>
                </div>
                <input
                  type="range"
                  min={0.5}
                  max={2.0}
                  step={0.1}
                  value={config.simSpeed}
                  onChange={(e) =>
                    onUpdateConfig({ simSpeed: parseFloat(e.target.value) })
                  }
                  className="lab-slider w-full"
                />
              </label>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
