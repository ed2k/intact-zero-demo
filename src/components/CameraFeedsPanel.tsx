import { useEffect, useRef } from 'react';
import { Camera } from 'lucide-react';
import type { CameraPreset } from '../sim/types';

interface CameraFeedsPanelProps {
  visible: boolean;
  isCollapsedRep: boolean;
  domainLabel: string;
  onBindCanvases: (
    overhead: HTMLCanvasElement | null,
    leftWrist: HTMLCanvasElement | null,
    rightWrist: HTMLCanvasElement | null
  ) => void;
  onFocusCamera: (preset: CameraPreset) => void;
}

const FEEDS: Array<{
  key: 'overhead' | 'leftWrist' | 'rightWrist';
  title: string;
  channel: string;
  preset: CameraPreset;
}> = [
  { key: 'overhead', title: 'Overhead', channel: 'Cam 0', preset: 'overhead' },
  { key: 'leftWrist', title: 'Left Wrist', channel: 'Cam 1', preset: 'closeup' },
  { key: 'rightWrist', title: 'Right Wrist', channel: 'Cam 2', preset: 'front-bench' },
];

export function CameraFeedsPanel({
  visible,
  isCollapsedRep,
  domainLabel,
  onBindCanvases,
  onFocusCamera,
}: CameraFeedsPanelProps) {
  const overheadRef = useRef<HTMLCanvasElement | null>(null);
  const leftWristRef = useRef<HTMLCanvasElement | null>(null);
  const rightWristRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    if (!visible) {
      onBindCanvases(null, null, null);
      return;
    }
    onBindCanvases(overheadRef.current, leftWristRef.current, rightWristRef.current);
    return () => {
      onBindCanvases(null, null, null);
    };
  }, [visible, onBindCanvases]);

  if (!visible) return null;

  const getRef = (key: 'overhead' | 'leftWrist' | 'rightWrist') => {
    if (key === 'overhead') return overheadRef;
    if (key === 'leftWrist') return leftWristRef;
    return rightWristRef;
  };

  return (
    <aside
      aria-label="Three-camera policy input feeds"
      className={`fixed top-14 right-5 z-10 hidden sm:flex flex-col gap-2 rounded-xl border bg-[#0d1118]/95 p-2.5 shadow-xl transition-colors duration-200 ${
        isCollapsedRep ? 'border-red-500/60' : 'border-slate-700/70'
      }`}
    >
      {/* Header metadata (clean unboxed text, zero pills, zero pulsing dots) */}
      <div className="flex items-center justify-between gap-4 px-0.5 text-[11px]">
        <span className="inline-flex items-center gap-1.5 font-medium text-slate-200 whitespace-nowrap">
          <Camera className="w-3.5 h-3.5 text-slate-400" aria-hidden="true" />
          <span>3-Camera Input → JEPA Encoder</span>
        </span>
        <span className="font-mono tabular-nums text-slate-400 whitespace-nowrap">
          {domainLabel} · 160×100 RGB
        </span>
      </div>

      {/* Three Live Camera Frames */}
      <div className="flex items-stretch gap-2">
        {FEEDS.map((feed) => (
          <button
            key={feed.key}
            type="button"
            onClick={() => onFocusCamera(feed.preset)}
            title={`Focus main view near ${feed.title}`}
            className="group flex flex-col gap-1 text-left focus-visible:outline-2 focus-visible:outline-blue-500 rounded-md"
          >
            <div className="relative w-[132px] h-[82px] overflow-hidden rounded-md border border-slate-800 group-hover:border-blue-500/80 bg-[#07090e] transition-colors">
              <canvas
                ref={getRef(feed.key)}
                width={160}
                height={100}
                className="w-full h-full block object-cover"
                aria-label={`${feed.title} RGB camera stream`}
              />
            </div>
            <div className="flex items-center justify-between px-0.5 text-[10.5px] leading-none">
              <span className="font-medium text-slate-300 group-hover:text-white whitespace-nowrap">
                {feed.title}
              </span>
              <span className="font-mono text-slate-500 whitespace-nowrap">
                {feed.channel}
              </span>
            </div>
          </button>
        ))}
      </div>
    </aside>
  );
}
