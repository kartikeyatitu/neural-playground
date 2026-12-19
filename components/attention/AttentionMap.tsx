"use client";

import { useState } from "react";
import { formatCell, percent } from "./format";
import { Figure } from "./Figure";

interface AttentionMapProps {
  id: string;
  caption: string;
  rowLabels: readonly string[];
  columnLabels: readonly string[];
  weights: readonly (readonly number[])[];
  /** Blocked cells (false) are marked ✗; omitted means every cell is allowed. */
  allowed?: readonly (readonly boolean[])[];
  note?: string;
}

/** Background for a weight in [0, 1]: the accent blue, more opaque for larger weights. */
const cellBackground = (weight: number) => `rgba(59, 130, 246, ${(0.06 + 0.84 * weight).toFixed(3)})`;

/**
 * Attention weights as a heatmap: rows are queries, columns are keys, each row sums to 1.
 * Choosing a query (the row buttons) shows its distribution as labelled bars. Every cell also
 * prints its value, so colour is never the only way to read it. The weights arrive as data.
 */
export function AttentionMap({ id, caption, rowLabels, columnLabels, weights, allowed, note }: AttentionMapProps) {
  const [selected, setSelected] = useState(0);
  const captionId = `${id}-caption`;
  const row = weights[selected] ?? [];
  const isAllowed = (i: number, j: number) => allowed?.[i]?.[j] ?? true;
  const fullyMasked = row.every((w, j) => w === 0 && !isAllowed(selected, j));
  const strongest = row.indexOf(Math.max(...row));

  return (
    <Figure caption={caption} captionId={captionId} {...(note ? { note } : {})}>
      <div
        role="region"
        aria-labelledby={captionId}
        tabIndex={0}
        className="-mx-1 overflow-x-auto px-1 pb-1 focus-visible:outline-2 focus-visible:outline-accent"
      >
        <table className="border-collapse text-center font-mono text-xs sm:text-sm">
          <thead>
            <tr>
              <td className="px-2 py-1 text-left font-sans text-[11px] text-muted">query ↓ key →</td>
              {columnLabels.map((label, j) => (
                <th key={j} scope="col" className="min-w-12 px-1 py-1 text-[11px] font-normal text-muted">
                  {label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {weights.map((values, i) => (
              <tr key={i} className={i === selected ? "outline outline-2 -outline-offset-1 outline-blue-300" : ""}>
                <th scope="row" className="px-1 py-0.5 text-left font-normal">
                  <button
                    type="button"
                    aria-pressed={i === selected}
                    onClick={() => setSelected(i)}
                    className={`w-full rounded-md px-2 py-1 text-left text-[11px] focus-visible:outline-2 focus-visible:outline-accent ${
                      i === selected ? "bg-accent text-white" : "text-muted hover:bg-canvas hover:text-fg"
                    }`}
                  >
                    {rowLabels[i]}
                  </button>
                </th>
                {values.map((weight, j) =>
                  isAllowed(i, j) ? (
                    <td key={j} className="border border-surface px-2 py-1.5 text-fg tabular-nums" style={{ background: cellBackground(weight) }}>
                      {formatCell(weight, 2)}
                    </td>
                  ) : (
                    <td key={j} className="border border-surface bg-canvas px-2 py-1.5 text-rose-300/80">
                      <span aria-hidden="true">✗</span>
                      <span className="sr-only">blocked, weight 0</span>
                    </td>
                  ),
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="flex flex-col gap-2 rounded-xl bg-canvas p-3" aria-live="polite">
        <p className="text-sm text-fg">
          Query <span className="font-mono text-blue-300">{rowLabels[selected]}</span>{" "}
          {fullyMasked
            ? "may attend to no key: its row is fully masked, so every weight is 0."
            : `gives ${percent(row[strongest] ?? 0)} of its attention to ${columnLabels[strongest] ?? ""}.`}
        </p>
        <ul className="flex flex-col gap-1.5">
          {row.map((weight, j) => (
            <li key={j} className="grid grid-cols-[3rem_minmax(0,1fr)_3.5rem] items-center gap-2 text-xs">
              <span className="font-mono text-muted">{columnLabels[j]}</span>
              <span className="h-2.5 rounded-full bg-surface" aria-hidden="true">
                <span className="block h-full rounded-full bg-accent" style={{ width: `${weight * 100}%` }} />
              </span>
              <span className="text-right font-mono text-fg">{isAllowed(selected, j) ? formatCell(weight, 4) : "blocked"}</span>
            </li>
          ))}
        </ul>
      </div>
      <p className="text-xs text-muted">Choose a query on the left to see how its weight is spread over the keys. Darker blue means more weight.</p>
    </Figure>
  );
}
