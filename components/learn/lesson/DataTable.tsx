import { RichText } from "./RichText";

interface DataTableProps {
  id: string;
  caption: string;
  columns: readonly string[];
  rows: readonly (readonly string[])[];
}

/**
 * Comparison table. On narrow screens it scrolls horizontally inside its own frame,
 * so the page itself never overflows. The frame is focusable so keyboard users can scroll it.
 */
export function DataTable({ id, caption, columns, rows }: DataTableProps) {
  const captionId = `${id}-caption`;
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
        <table className="w-full min-w-[34rem] border-collapse text-left text-sm">
          <thead className="bg-surface">
            <tr>
              {columns.map((column) => (
                <th key={column} scope="col" className="px-4 py-2.5 font-medium text-fg">
                  {column}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, rowIndex) => (
              <tr key={rowIndex} className="border-t border-line">
                {row.map((cell, cellIndex) =>
                  cellIndex === 0 ? (
                    <th key={cellIndex} scope="row" className="px-4 py-2.5 align-top font-medium text-fg">
                      <RichText text={cell} />
                    </th>
                  ) : (
                    <td key={cellIndex} className="px-4 py-2.5 align-top text-muted">
                      <RichText text={cell} />
                    </td>
                  ),
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </figure>
  );
}
