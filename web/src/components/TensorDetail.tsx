import type { PlanTrace, TensorRow } from "../types";

/** What a tensor is, in words, from its name and kind. */
function describe(t: TensorRow): string {
  const layer = /(\d+)$/.exec(t.name)?.[1];
  if (t.kind === "grad") return `gradient of ${t.name.slice(1)}, consumed by the update or the layer below`;
  if (t.kind === "recomputed") return "an activation recomputed during backward instead of kept";
  if (t.name.startsWith("z")) return `layer ${layer}: input times weights, before the bias`;
  if (t.name.startsWith("a")) return `layer ${layer}: after the bias, before the activation`;
  if (t.name.startsWith("h")) return `layer ${layer}: after ReLU, the next layer's input`;
  return t.kind;
}

/** The selected tensor in full, and how many others reuse its bytes at other times: packing made visible. */
export function TensorDetail({ plan, name }: { plan: PlanTrace; name: string | null }) {
  const t = plan.tensors.find((x) => x.name === name && x.interval);
  if (!t) return <p className="detail-empty">Select a tensor in the map or the list to see what it is and where it lives.</p>;
  const iv = t.interval!;
  const sharers = plan.tensors.filter(
    (o) =>
      o !== t &&
      o.interval &&
      o.offset < t.offset + t.bytes &&
      t.offset < o.offset + o.bytes &&
      (o.interval.death < iv.birth || iv.death < o.interval.birth),
  ).length;
  return (
    <div className="tensor-detail" aria-live="polite">
      <p className="t-name">
        <span className="swatch" data-kind={t.kind} />
        <span className="num">{t.name}</span>
      </p>
      <p className="t-what">{describe(t)}</p>
      <dl className="t-facts">
        <div><dt>Shape</dt><dd className="num">{t.rows}×{t.cols}</dd></div>
        <div><dt>Bytes</dt><dd className="num">{t.bytes.toLocaleString("en-US")}</dd></div>
        <div><dt>Offset</dt><dd className="num">+{(t.offset - plan.persistent_bytes).toLocaleString("en-US")}</dd></div>
        <div><dt>Live</dt><dd className="num">steps {iv.birth}–{iv.death}</dd></div>
      </dl>
      <p className="t-share">
        {sharers === 0 ? "No other tensor reuses these bytes." : `${sharers} other tensor${sharers === 1 ? "" : "s"} reuse these bytes at other steps.`}
      </p>
    </div>
  );
}
