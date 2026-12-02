import { useEffect, useState } from "react";
import sample from "./sample.json";
import { SlabMap } from "./components/SlabMap";
import { TensorDetail } from "./components/TensorDetail";
import { TensorTable } from "./components/TensorTable";
import { LossCurve } from "./components/LossCurve";
import type { Trace } from "./types";

const kib = (b: number) => `${(b / 1024).toFixed(1)} KiB`;

async function load(): Promise<Trace> {
  try {
    const r = await fetch("trace.json", { cache: "no-store" });
    if (r.ok && (r.headers.get("content-type") ?? "").includes("json")) return (await r.json()) as Trace;
  } catch {
    // no trace next to the page
  }
  return sample as unknown as Trace;
}

export function App() {
  const [trace, setTrace] = useState<Trace | null>(null);
  const [which, setWhich] = useState(0);
  const [focus, setFocus] = useState<string | null>(null);

  useEffect(() => {
    load().then((t) => {
      setTrace(t);
      // Open with the biggest scratch tensor selected, so the drawer explains something from the first look.
      const scratch = t.plans.at(-1)!.tensors.filter((x) => x.interval);
      setFocus(scratch.reduce((a, b) => (b.bytes > a.bytes ? b : a), scratch[0]!)?.name ?? null);
      setWhich(t.plans.length - 1);
    });
  }, []);

  if (!trace) return <main className="shell" aria-busy="true" />;
  const plan = trace.plans[which]!;
  const packed = trace.plans.at(-1)!; // the headline is always the packed plan's saving, whichever view is shown
  const saved = 1 - packed.scratch_bytes / packed.bump_scratch_bytes;

  return (
    <main className="shell">
      <header className="top">
        <h1><img className="mark" src="./favicon.svg" alt="" />arenaloom <span>arena</span></h1>
        <p className="source" role="status">
          {trace.source === "sample" ? <>Sample data · run <code>arenaloom train --out web/public/trace.json</code> for yours</> : "Your trace"}
        </p>
      </header>
      <div className="poster">
        <p className="saving">
          Packing cuts scratch memory by <strong>{Math.round(saved * 100)}%</strong>.
          <span>Tensors that are never alive together share the same bytes.</span>
        </p>
        <div>
      <p className="lede">
        An MLP of widths {trace.mlp.widths.join(" → ")}, batch {trace.mlp.batch}: one training step is {packed.program.length} ops in{" "}
        <strong>{kib(packed.arena_bytes)}</strong> of caller-owned memory, allocated nothing at run time.
      </p>

      <dl className="figures">
        <div data-lead><dt>Saved by packing</dt><dd>{Math.round(saved * 100)}%</dd></div>
        <div><dt>Weights, inputs, loss</dt><dd>{kib(packed.persistent_bytes)}</dd></div>
        <div><dt>Scratch, nothing reused</dt><dd>{kib(packed.bump_scratch_bytes)}</dd></div>
        <div><dt>Scratch, packed</dt><dd>{kib(packed.scratch_bytes)}</dd></div>
        {trace.budget_bytes !== null && <div><dt>Budget</dt><dd>{kib(trace.budget_bytes)}</dd></div>}
      </dl>
        </div>
      </div>

      <div className="workspace">
        <div className="map-area">
          <section aria-labelledby="map-h">
            <div className="map-head">
              <h2 id="map-h">Scratch over one training step</h2>
              <fieldset className="pick">
                <legend className="sr">Placement</legend>
                {trace.plans.map((p, i) => (
                  <label key={p.packer}>
                    <input type="radio" name="packer" checked={i === which} onChange={() => setWhich(i)} />
                    {p.packer === "bump" ? "Nothing reused" : "Packed"}
                  </label>
                ))}
              </fieldset>
            </div>
            <SlabMap plan={plan} focus={focus} onFocus={setFocus} />
          </section>
          {trace.losses.length > 0 && (
            <section aria-labelledby="l-h" className="loss-area">
              <h2 id="l-h">Loss over {trace.losses.length} training steps</h2>
              <LossCurve losses={trace.losses} />
            </section>
          )}
        </div>
        <aside className="drawer" aria-labelledby="t-h">
          <TensorDetail plan={plan} name={focus} />
          <h2 id="t-h">
            Scratch tensors{" "}
            <span className="count">
              {plan.tensors.filter((t) => t.interval).length} of {plan.tensors.length}. The other {plan.tensors.filter((t) => !t.interval).length} (weights, inputs, loss) stay for the whole step.
            </span>
          </h2>
          <TensorTable plan={plan} focus={focus} onFocus={setFocus} />
        </aside>
      </div>
    </main>
  );
}
