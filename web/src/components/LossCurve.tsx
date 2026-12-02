import { useWidth } from "../useWidth";

const H = 180;
const LEFT = 48;

/** Training loss per step, on a linear scale from zero. */
export function LossCurve({ losses }: { losses: number[] }) {
  const [box, W] = useWidth<HTMLElement>(420);
  const max = Math.max(...losses);
  const x = (i: number) => LEFT + (i / (losses.length - 1)) * (W - LEFT - 8);
  const y = (v: number) => 8 + (1 - v / max) * (H - 32);
  const d = losses.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join("");
  return (
    <figure className="loss" ref={box}>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Loss from ${losses[0]!.toFixed(3)} to ${losses.at(-1)!.toFixed(3)} over ${losses.length} steps`}>
        <line className="grid" x1={LEFT} x2={W - 8} y1={y(0)} y2={y(0)} />
        <text className="axis" x={LEFT - 8} y={y(max) + 4} textAnchor="end">{max.toFixed(2)}</text>
        <text className="axis" x={LEFT - 8} y={y(0) + 4} textAnchor="end">0</text>
        <path d={d} className="curve" />
        <text className="axis" x={W - 8} y={H - 4} textAnchor="end">step {losses.length - 1}</text>
      </svg>
    </figure>
  );
}
