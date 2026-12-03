import { useState } from "react";
import type { PlanTrace } from "../types";
import { useWidth } from "../useWidth";

const PAD = { left: 64, right: 12, top: 8, bottom: 28 };

/**
 * Every scratch tensor as a rectangle: across, the program steps it is alive; down, the bytes it
 * occupies. Packing is visible as rectangles stacked into the same rows once their owners have died.
 */
export function SlabMap({ plan, focus, onFocus }: { plan: PlanTrace; focus: string | null; onFocus: (n: string | null) => void }) {
  const [box, W] = useWidth<HTMLElement>(960);
  const [hover, setHover] = useState<string | null>(null);
  const H = Math.round(Math.min(380, Math.max(320, W * 0.45)));
  const scratch = plan.tensors.filter((t) => t.interval);
  const steps = plan.program.length;
  const top = plan.bump_scratch_bytes; // same vertical scale for both placements, so the saving is visible
  const sx = (s: number) => PAD.left + (s / steps) * (W - PAD.left - PAD.right);
  const sy = (b: number) => PAD.top + (b / top) * (H - PAD.top - PAD.bottom);
  // Round tick steps (in KiB) so labels read as whole numbers: the smallest of 1, 2, 4, 8, ... giving at most 6 ticks.
  const topKib = top / 1024;
  let step = 1;
  while (topKib / step > 6) step *= 2;
  const ticks = Array.from({ length: Math.floor(topKib / step) + 1 }, (_, i) => i * step);

  const ht = scratch.find((t) => t.name === hover);
  // The tip sits above the tensor's start, kept inside the chart's width
  const tip = ht && {
    t: ht,
    x: Math.min(Math.max(sx(ht.interval!.birth), PAD.left), W - 260),
    y: sy(ht.offset - plan.persistent_bytes),
  };

  return (
    <figure className="slab" ref={box}>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${scratch.length} scratch tensors over ${steps} steps in ${(plan.scratch_bytes / 1024).toFixed(1)} KiB`}>
        {ticks.map((k) => (
          <g key={k}>
            <line className="grid" x1={PAD.left} x2={W - PAD.right} y1={sy(k * 1024)} y2={sy(k * 1024)} />
            <text className="axis" x={PAD.left - 8} y={sy(k * 1024) + 4} textAnchor="end">{k} KiB</text>
          </g>
        ))}
        {plan.scratch_bytes < top && (
          <g className="reclaimed">
            <rect x={PAD.left} y={sy(plan.scratch_bytes)} width={W - PAD.left - PAD.right} height={sy(top) - sy(plan.scratch_bytes)} />
            <text x={(PAD.left + W - PAD.right) / 2} y={(sy(plan.scratch_bytes) + sy(top)) / 2} textAnchor="middle">
              reclaimed by packing: {((top - plan.scratch_bytes) / 1024).toFixed(1)} KiB
            </text>
          </g>
        )}
        {scratch.map((t) => {
          const iv = t.interval!;
          const y0 = sy(t.offset - plan.persistent_bytes);
          return (
            <rect
              key={t.name}
              data-kind={t.kind}
              data-focus={focus === t.name || undefined}
              x={sx(iv.birth)}
              y={y0}
              width={Math.max(2, sx(iv.death + 1) - sx(iv.birth) - 1)}
              height={Math.max(1, sy(t.bytes) - sy(0) - 1)}
              onMouseEnter={() => {
                setHover(t.name);
                onFocus(t.name);
              }}
              onMouseLeave={() => setHover(null)}
              onClick={() => onFocus(focus === t.name ? null : t.name)}
            />
          );
        })}
        {/* Drawn after the tensors so none of them breaks the line */}
        <line className="used" x1={PAD.left} x2={W - PAD.right} y1={sy(plan.scratch_bytes)} y2={sy(plan.scratch_bytes)} />
        <text className="axis" x={PAD.left} y={H - 8}>step 0</text>
        <text className="axis" x={W - PAD.right} y={H - 8} textAnchor="end">step {steps - 1}</text>
      </svg>
      {tip && (
        <p className="slab-tip" aria-hidden="true" style={{ left: tip.x, top: tip.y }}>
          <strong>{tip.t.name}</strong> {tip.t.rows}×{tip.t.cols} · {tip.t.bytes} B · steps {tip.t.interval!.birth}–{tip.t.interval!.death}
        </p>
      )}
      <figcaption>
        <span className="key" data-k="activation">activation</span>
        <span className="key" data-k="grad">gradient</span>
        {scratch.some((t) => t.kind === "recomputed") && <span className="key" data-k="recomputed">recomputed</span>}
        <span className="note">The line marks the end of the scratch region; the scale is the unpacked size.</span>
      </figcaption>
    </figure>
  );
}
