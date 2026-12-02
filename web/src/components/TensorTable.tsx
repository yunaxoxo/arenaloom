import type { PlanTrace } from "../types";

/** The same tensors as the map, as text: sortable by eye, readable by a screen reader. */
export function TensorTable({ plan, focus, onFocus }: { plan: PlanTrace; focus: string | null; onFocus: (n: string | null) => void }) {
  const rows = plan.tensors.filter((t) => t.interval).sort((a, b) => a.offset - b.offset || a.interval!.birth - b.interval!.birth);
  return (
    <div className="table-scroll" tabIndex={0} aria-label="Scratch tensors">
      <table>
        <thead>
          <tr>
            <th scope="col">tensor</th>
            <th scope="col">shape</th>
            <th scope="col">offset</th>
            <th scope="col">bytes</th>
            <th scope="col">live steps</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((t) => (
            <tr
              key={t.name}
              data-focus={focus === t.name || undefined}
              tabIndex={0}
              aria-selected={focus === t.name}
              onMouseEnter={() => onFocus(t.name)}
              onFocus={() => onFocus(t.name)}
              onClick={() => onFocus(focus === t.name ? null : t.name)}
              onKeyDown={(e) => {
                // Arrow keys walk the list; the map follows.
                const next = e.key === "ArrowDown" ? e.currentTarget.nextElementSibling : e.key === "ArrowUp" ? e.currentTarget.previousElementSibling : null;
                if (next instanceof HTMLElement) {
                  e.preventDefault();
                  next.focus();
                }
              }}
            >
              <th scope="row"><span className="swatch" data-kind={t.kind} />{t.name}</th>
              <td className="num">{t.rows}×{t.cols}</td>
              <td className="num">+{t.offset - plan.persistent_bytes}</td>
              <td className="num">{t.bytes}</td>
              <td className="num">{t.interval!.birth}–{t.interval!.death}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
