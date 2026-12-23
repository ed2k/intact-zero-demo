import { useEffect, useRef } from 'react';
import type { SimTelemetry } from '../sim/types';

interface SadlLatentCanvasProps {
  telemetry: SimTelemetry;
}

/**
 * Dual compact canvas visualizer for the JEPA Latent Manifold (z_t -> z_g)
 * and the 16-dim Encoder Singular Value Spectrum + SADL Demand-Supply Balance.
 */
export function SadlLatentCanvas({ telemetry }: SadlLatentCanvasProps) {
  const manifoldRef = useRef<HTMLCanvasElement | null>(null);
  const spectrumRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = manifoldRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = 220;
    const h = 112;
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Background
    ctx.fillStyle = '#090c12';
    ctx.fillRect(0, 0, w, h);

    // Subtle axes
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.moveTo(w / 2, 0);
    ctx.lineTo(w / 2, h);
    ctx.stroke();

    // Unit hypersphere reference ellipse
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.12)';
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.ellipse(w / 2, h / 2, w * 0.36, h * 0.38, 0, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);

    const toPx = (pt: { x: number; y: number }) => ({
      px: w / 2 + pt.x * (w * 0.38),
      py: h / 2 - pt.y * (h * 0.4),
    });

    const isCollapsed = telemetry.collapseRatio > 0.45;
    const trailColor = isCollapsed
      ? '239, 68, 68'
      : telemetry.policyMode === 'jepa-cem'
        ? '245, 158, 11'
        : '59, 130, 246';

    // Draw latent trajectory trail
    const trail = telemetry.latentTrail;
    if (trail.length > 1) {
      for (let i = 1; i < trail.length; i++) {
        const a = toPx(trail[i - 1]);
        const b = toPx(trail[i]);
        const alpha = (1 - trail[i].age) * 0.85;
        ctx.strokeStyle = `rgba(${trailColor}, ${alpha.toFixed(2)})`;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(a.px, a.py);
        ctx.lineTo(b.px, b.py);
        ctx.stroke();
      }
    }

    const goalPx = toPx(telemetry.goalLatent2D);
    const predPx = toPx(telemetry.predictedLatent2D);
    const curPt = trail.length > 0 ? toPx(trail[trail.length - 1]) : { px: w / 2, py: h / 2 };

    // Intent vector dashed line z_t -> z_g
    ctx.strokeStyle = 'rgba(147, 197, 253, 0.55)';
    ctx.setLineDash([4, 3]);
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(curPt.px, curPt.py);
    ctx.lineTo(goalPx.px, goalPx.py);
    ctx.stroke();
    ctx.setLineDash([]);

    // One-step JEPA predictor arrow z_t -> z_hat
    ctx.strokeStyle = '#e2e8f0';
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(curPt.px, curPt.py);
    ctx.lineTo(predPx.px, predPx.py);
    ctx.stroke();

    // Goal latent marker z_g
    ctx.strokeStyle = '#60a5fa';
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.arc(goalPx.px, goalPx.py, 5.5, 0, Math.PI * 2);
    ctx.stroke();

    // Current latent dot z_t
    ctx.fillStyle = isCollapsed ? '#ef4444' : '#3b82f6';
    ctx.beginPath();
    ctx.arc(curPt.px, curPt.py, 4, 0, Math.PI * 2);
    ctx.fill();

    // Crisp corner labels
    ctx.font = '500 10px "IBM Plex Mono", monospace';
    ctx.fillStyle = '#94a3b8';
    ctx.fillText('z_t', curPt.px + 7, curPt.py + 3);
    ctx.fillStyle = '#60a5fa';
    ctx.fillText('z_g', goalPx.px + 8, goalPx.py + 3);
  }, [telemetry]);

  useEffect(() => {
    const canvas = spectrumRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = 240;
    const h = 112;
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    ctx.fillStyle = '#090c12';
    ctx.fillRect(0, 0, w, h);

    // Subtle horizontal gridlines
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.1)';
    ctx.lineWidth = 1;
    for (let g = 1; g <= 3; g++) {
      const gy = Math.round((h - 18) * (g / 4)) + 6;
      ctx.beginPath();
      ctx.moveTo(8, gy);
      ctx.lineTo(w - 8, gy);
      ctx.stroke();
    }

    const vals = telemetry.singularValues;
    const count = vals.length;
    const padX = 10;
    const gap = 3;
    const barW = (w - padX * 2 - gap * (count - 1)) / count;
    const maxH = h - 24;
    const isCollapsed = telemetry.collapseRatio > 0.45;

    for (let i = 0; i < count; i++) {
      const v = Math.max(0.03, Math.min(1, vals[i]));
      const bh = v * maxH;
      const x = padX + i * (barW + gap);
      const y = h - 14 - bh;

      if (isCollapsed) {
        ctx.fillStyle = i === 0 ? '#ef4444' : 'rgba(239, 68, 68, 0.32)';
      } else {
        ctx.fillStyle = i < 4 ? '#3b82f6' : 'rgba(96, 165, 250, 0.72)';
      }
      ctx.fillRect(x, y, barW, bh);
    }

    ctx.font = '500 9.5px "IBM Plex Mono", monospace';
    ctx.fillStyle = '#94a3b8';
    ctx.fillText('σ₁', padX, h - 3);
    ctx.fillText('σ₈', w / 2 - 6, h - 3);
    ctx.fillText('σ₁₆', w - padX - 18, h - 3);
  }, [telemetry]);

  const supplyRatio = Math.min(1, telemetry.encoderSupply / Math.max(0.01, telemetry.projectorDemand));
  const isCollapsed = telemetry.collapseRatio > 0.45;

  return (
    <div className="grid grid-cols-1 md:grid-cols-3 gap-4 items-stretch">
      {/* 1. JEPA Latent Manifold */}
      <div className="flex flex-col gap-1.5">
        <div className="flex items-center justify-between text-xs text-slate-300">
          <span className="font-medium">JEPA Latent Manifold (2D)</span>
          <span className="font-mono tabular-nums text-slate-400">
            ‖z−z_g‖ {telemetry.latentDistance.toFixed(2)}
          </span>
        </div>
        <canvas
          ref={manifoldRef}
          className="w-full h-[112px] rounded-md border border-slate-800 bg-[#090c12]"
          aria-label="JEPA 2D latent manifold trajectory"
        />
      </div>

      {/* 2. Encoder Singular Value Spectrum */}
      <div className="flex flex-col gap-1.5">
        <div className="flex items-center justify-between text-xs text-slate-300">
          <span className="font-medium">Encoder Singular Spectrum</span>
          <span
            className={`font-mono tabular-nums ${
              isCollapsed ? 'text-red-400' : 'text-blue-400'
            }`}
          >
            Rank {telemetry.effectiveRank.toFixed(1)}/{telemetry.maxRank}
          </span>
        </div>
        <canvas
          ref={spectrumRef}
          className="w-full h-[112px] rounded-md border border-slate-800 bg-[#090c12]"
          aria-label="Encoder covariance singular value spectrum"
        />
      </div>

      {/* 3. SADL Supply-Demand Geometry */}
      <div className="flex flex-col justify-between gap-2 rounded-md border border-slate-800 bg-[#090c12] px-3 py-2.5">
        <div className="flex items-center justify-between text-xs">
          <span className="font-medium text-slate-200">SADL Supply vs. Demand</span>
          <span
            className={`font-mono text-[11px] font-medium ${
              isCollapsed ? 'text-red-400' : 'text-emerald-400'
            }`}
          >
            {isCollapsed ? 'Collapse Detected' : 'Isotropic Supply'}
          </span>
        </div>

        <div className="space-y-2">
          <div>
            <div className="flex justify-between text-[11px] text-slate-400 mb-1">
              <span>Encoder Supply (σ_s)</span>
              <span className="font-mono tabular-nums text-slate-200">
                {telemetry.encoderSupply.toFixed(3)}
              </span>
            </div>
            <div className="h-1.5 w-full rounded-full bg-slate-800 overflow-hidden">
              <div
                className={`h-full transition-all duration-150 ${
                  isCollapsed ? 'bg-red-500' : 'bg-blue-500'
                }`}
                style={{ width: `${Math.max(4, Math.min(100, supplyRatio * 100))}%` }}
              />
            </div>
          </div>

          <div>
            <div className="flex justify-between text-[11px] text-slate-400 mb-1">
              <span>Projector Demand (σ_d)</span>
              <span className="font-mono tabular-nums text-slate-200">
                {telemetry.projectorDemand.toFixed(3)}
              </span>
            </div>
            <div className="h-1.5 w-full rounded-full bg-slate-800 overflow-hidden">
              <div className="h-full bg-slate-400" style={{ width: '96%' }} />
            </div>
          </div>
        </div>

        <div className="flex items-center justify-between border-t border-slate-800/80 pt-1.5 text-[11px]">
          <span className="font-mono text-slate-400">L_SADL = λ·[τ·σ_d − σ_s]₊²</span>
          <span
            className={`font-mono tabular-nums font-medium ${
              telemetry.sadlLoss > 0.08 ? 'text-red-400' : 'text-slate-200'
            }`}
          >
            {telemetry.sadlLoss.toFixed(3)}
          </span>
        </div>
      </div>
    </div>
  );
}
