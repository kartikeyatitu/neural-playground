import { formatCell } from "@/components/attention/format";
import { divergingColor } from "@/lib/visualization/charts";

interface SelectableGridProps {
  /** Short name used in labels, e.g. "S" or "A". */
  name: string;
  caption: string;
  rowLabels: readonly string[];
  columnLabels: readonly string[];
  values: readonly (readonly number[])[];
  digits?: number;
  /** "scores": any real numbers, blue positive / amber negative. "weights": 0 to 1, more blue = more weight. */
  colour: "scores" | "weights";
  /** Blocked cells (false) show ✗ instead of a value. */
  allowed?: readonly (readonly boolean[])[];
  /** "cell": every cell is a button. "row": the row labels are buttons. */
  mode: "cell" | "row";
  selectedRow: number;
  selectedColumn?: number;
  onSelect: (row: number, column: number) => void;
}

const weightBackground = (weight: number) => `rgba(59, 130, 246, ${(0.06 + 0.84 * Math.min(1, Math.max(0, weight))).toFixed(3)})`;

/**
 * A matrix of scores or weights coloured by value, with every value printed, so colour is never
 * the only cue. The learner selects a cell (scores) or a row (weights) with mouse or keyboard;
 * the selection is shown by an outline and by aria-pressed.
 */
export function SelectableGrid({ name, caption, rowLabels, columnLabels, values, digits = 2, colour, allowed, mode, selectedRow, selectedColumn, onSelect }: SelectableGridProps) {
  const limit = Math.max(1, ...values.flat().filter(Number.isFinite).map(Math.abs));
  const background = (value: number) => (colour === "weights" ? weightBackground(value) : divergingColor(value, [-limit, limit]));
  const isAllowed = (i: number, j: number) => allowed?.[i]?.[j] ?? true;

  return (
    <figure className="flex min-w-0 flex-col gap-2">
      <figcaption className="text-sm font-medium text-fg">{caption}</figcaption>
      <div className="-mx-1 overflow-x-auto px-1 pb-1">
        <table className="border-collapse text-center font-mono text-xs sm:text-sm">
          <thead>
            <tr>
              <td className="px-2 py-1 text-left font-sans text-[11px] whitespace-nowrap text-muted">query ↓ key →</td>
              {columnLabels.map((label, j) => (
                <th key={j} scope="col" className={`min-w-12 px-1 py-1 text-[11px] font-normal ${selectedColumn === j ? "text-fg" : "text-muted"}`}>
                  {label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {values.map((row, i) => (
              <tr key={i}>
                <th scope="row" className="px-1 py-0.5 text-left font-normal">
                  {mode === "row" ? (
                    <button
                      type="button"
                      aria-pressed={i === selectedRow}
                      aria-label={`Query ${rowLabels[i] ?? i}`}
                      onClick={() => onSelect(i, selectedColumn ?? 0)}
                      className={`w-full rounded-md px-2 py-1 text-left text-[11px] focus-visible:outline-2 focus-visible:outline-accent ${
                        i === selectedRow ? "bg-accent text-white" : "text-muted hover:bg-canvas hover:text-fg"
                      }`}
                    >
                      {rowLabels[i]}
                    </button>
                  ) : (
                    <span className={`px-2 text-[11px] ${i === selectedRow ? "text-fg" : "text-muted"}`}>{rowLabels[i]}</span>
                  )}
                </th>
                {row.map((value, j) => {
                  const selected = mode === "cell" ? i === selectedRow && j === selectedColumn : i === selectedRow;
                  if (!isAllowed(i, j)) {
                    return (
                      <td key={j} className={`border border-surface bg-canvas px-2 py-1.5 text-rose-300/80 ${selected ? "outline-2 -outline-offset-2 outline-blue-300" : ""}`}>
                        <span aria-hidden="true">✗</span>
                        <span className="sr-only">blocked, weight 0</span>
                      </td>
                    );
                  }
                  const text = formatCell(value, digits);
                  return (
                    <td key={j} className="border border-surface p-0" style={{ background: background(value) }}>
                      {mode === "cell" ? (
                        <button
                          type="button"
                          aria-pressed={selected}
                          aria-label={`${name}: query ${rowLabels[i] ?? i}, key ${columnLabels[j] ?? j}, ${text}`}
                          onClick={() => onSelect(i, j)}
                          className={`block w-full px-2 py-1.5 text-fg tabular-nums focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-white ${
                            selected ? "font-semibold outline-2 -outline-offset-2 outline-blue-300" : ""
                          }`}
                        >
                          {text}
                        </button>
                      ) : (
                        <span className={`block px-2 py-1.5 text-fg tabular-nums ${selected ? "font-semibold" : ""}`}>{text}</span>
                      )}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </figure>
  );
}
