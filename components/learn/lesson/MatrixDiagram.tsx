import type { LookupToken } from "@/content/lessons/types";
import { formatNumber, formatVector } from "@/lib/embeddings/vector-math";

interface MatrixDiagramProps {
  id: string;
  caption: string;
  rowLabels: readonly string[];
  columnLabels: readonly string[];
  values: readonly (readonly number[])[];
  lookup?: readonly LookupToken[];
  note?: string;
}

/**
 * A small numeric matrix. Row numbers are the row indices, so for an embedding table they
 * are the token IDs. With `lookup`, selected rows are highlighted, marked in a text column
 * (not by colour alone) and listed below in sequence order: the lookup's output.
 */
export function MatrixDiagram({ id, caption, rowLabels, columnLabels, values, lookup, note }: MatrixDiagramProps) {
  const captionId = `${id}-caption`;
  const positionsOf = (row: number) =>
    (lookup ?? []).flatMap((token, position) => (token.id === row ? [position] : []));

  return (
    <figure className="flex flex-col gap-4 rounded-2xl bg-surface p-5 sm:p-6">
      <figcaption id={captionId} className="font-medium text-fg">
        {caption}
      </figcaption>

      {lookup && (
        <ol aria-label="Input token IDs" className="flex flex-wrap gap-2">
          {lookup.map((token, position) => (
            <li
              key={position}
              className="flex flex-col items-center rounded-lg border border-line bg-canvas px-3 py-1.5"
            >
              <span className="font-mono text-sm text-fg">{token.text}</span>
              <span className="font-mono text-xs text-blue-300">ID {token.id}</span>
            </li>
          ))}
        </ol>
      )}

      <div
        role="region"
        aria-labelledby={captionId}
        tabIndex={0}
        className="overflow-x-auto rounded-xl border border-line focus-visible:outline-2 focus-visible:outline-accent"
      >
        <table className="w-full min-w-max border-collapse text-right font-mono text-sm">
          <thead className="bg-canvas">
            <tr>
              <th scope="col" className="px-3 py-2 text-left font-sans font-medium text-fg">
                Row
              </th>
              <th scope="col" className="px-3 py-2 text-left font-sans font-medium text-fg">
                Label
              </th>
              {columnLabels.map((label) => (
                <th key={label} scope="col" className="px-3 py-2 font-medium text-muted">
                  {label}
                </th>
              ))}
              {lookup && (
                <th scope="col" className="px-3 py-2 text-left font-sans font-medium text-fg">
                  Selected for
                </th>
              )}
            </tr>
          </thead>
          <tbody>
            {values.map((row, rowIndex) => {
              const positions = positionsOf(rowIndex);
              const selected = positions.length > 0;
              return (
                <tr key={rowIndex} className={`border-t border-line ${selected ? "bg-accent/15" : ""}`}>
                  <td className="px-3 py-2 text-left text-blue-300">{rowIndex}</td>
                  <th scope="row" className="px-3 py-2 text-left font-medium text-fg">
                    {rowLabels[rowIndex]}
                  </th>
                  {row.map((value, column) => (
                    <td key={column} className={`px-3 py-2 ${selected ? "text-fg" : "text-muted"}`}>
                      {formatNumber(value)}
                    </td>
                  ))}
                  {lookup && (
                    <td className="px-3 py-2 text-left font-sans text-xs text-muted">
                      {selected ? `position ${positions.join(" and ")}` : "—"}
                    </td>
                  )}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {lookup && (
        <div className="flex flex-col gap-2">
          <p className="text-sm font-medium text-fg">Output: one vector per token, in sequence order</p>
          <ol className="flex flex-col gap-1.5">
            {lookup.map((token, position) => (
              <li key={position} className="flex flex-wrap items-baseline gap-x-3 font-mono text-sm">
                <span className="w-24 shrink-0 text-muted">
                  {position}: {token.text}
                </span>
                <span className="text-blue-300">{formatVector(values[token.id] ?? [])}</span>
              </li>
            ))}
          </ol>
        </div>
      )}

      {note && <p className="border-t border-line pt-3 text-xs leading-5 text-muted">{note}</p>}
    </figure>
  );
}
