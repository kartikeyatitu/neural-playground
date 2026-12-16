import { formatNumber } from "@/lib/embeddings/vector-math";
import type { Matrix } from "@/lib/embeddings/vector-math";

interface MatrixGridProps {
  /** Unique prefix for IDs inside the grid. */
  id: string;
  caption: string;
  rowLabels: readonly string[];
  columnLabels: readonly string[];
  values: Matrix;
  /** Row to highlight (the looked-up row). */
  highlightedRow?: number | null;
  /** Text for an extra "Read by" column, per row; omit the column when not given. */
  rowNotes?: readonly (string | null)[];
  /** Makes each row label a button that selects the row. */
  onSelectRow?: (row: number) => void;
  /** Cells to show as filler (e.g. randomly initialised), dimmer and in italics. */
  fillerCells?: readonly (readonly boolean[])[];
  compact?: boolean;
  /** Header of the row-index column; "ID" for an embedding table. */
  indexHeader?: string;
  /** Header of the row-label column; "Token" for an embedding table. */
  labelHeader?: string;
}

/**
 * A numeric matrix with row indices (= token IDs for an embedding table). The highlighted row is
 * marked by colour and by its button's pressed state and note, never by colour alone. On narrow
 * screens it scrolls inside its own focusable frame, so the page never overflows.
 */
export function MatrixGrid({
  id,
  caption,
  rowLabels,
  columnLabels,
  values,
  highlightedRow = null,
  rowNotes,
  onSelectRow,
  fillerCells,
  compact = false,
  indexHeader = "ID",
  labelHeader = "Token",
}: MatrixGridProps) {
  const captionId = `${id}-caption`;
  const cell = compact ? "px-2 py-1" : "px-3 py-2";

  return (
    <figure className="flex flex-col gap-2">
      <figcaption id={captionId} className="text-sm font-medium text-fg">
        {caption}
      </figcaption>
      <div
        role="region"
        aria-labelledby={captionId}
        tabIndex={0}
        className="overflow-x-auto rounded-xl border border-line focus-visible:outline-2 focus-visible:outline-accent"
      >
        <table className={`w-full min-w-max border-collapse text-right font-mono ${compact ? "text-xs" : "text-sm"}`}>
          <thead className="bg-canvas">
            <tr>
              <th scope="col" className={`${cell} text-left font-sans font-medium text-fg`}>
                {indexHeader}
              </th>
              <th scope="col" className={`${cell} text-left font-sans font-medium text-fg`}>
                {labelHeader}
              </th>
              {columnLabels.map((label) => (
                <th key={label} scope="col" className={`${cell} font-medium text-muted`}>
                  {label}
                </th>
              ))}
              {rowNotes && (
                <th scope="col" className={`${cell} text-left font-sans font-medium text-fg`}>
                  Read by
                </th>
              )}
            </tr>
          </thead>
          <tbody>
            {values.map((row, rowIndex) => {
              const highlighted = rowIndex === highlightedRow;
              const label = rowLabels[rowIndex] ?? "";
              return (
                <tr key={rowIndex} className={`border-t border-line ${highlighted ? "bg-accent/20" : ""}`}>
                  <td className={`${cell} text-left text-blue-300`}>{rowIndex}</td>
                  <th scope="row" className={`${cell} text-left font-medium text-fg`}>
                    {onSelectRow ? (
                      <button
                        type="button"
                        aria-pressed={highlighted}
                        aria-label={`Row ${rowIndex}: ${label}`}
                        onClick={() => onSelectRow(rowIndex)}
                        className={`rounded px-1.5 py-0.5 hover:bg-surface focus-visible:outline-2 focus-visible:outline-accent ${
                          highlighted ? "bg-accent/30 text-fg" : ""
                        }`}
                      >
                        {label}
                      </button>
                    ) : (
                      label
                    )}
                  </th>
                  {row.map((value, column) => {
                    const filler = fillerCells?.[rowIndex]?.[column] ?? false;
                    return (
                      <td
                        key={column}
                        className={`${cell} tabular-nums ${
                          highlighted ? "font-semibold text-fg" : filler ? "text-muted/70 italic" : "text-muted"
                        }`}
                      >
                        {formatNumber(value)}
                      </td>
                    );
                  })}
                  {rowNotes && (
                    <td className={`${cell} text-left font-sans text-xs text-muted`}>{rowNotes[rowIndex] ?? "—"}</td>
                  )}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </figure>
  );
}
