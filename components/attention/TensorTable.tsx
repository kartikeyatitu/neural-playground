import type { TensorData } from "@/content/lessons/types";
import { ROLE_STYLE, formatCell, shapeLabel, type Role } from "./format";

interface TensorTableProps {
  tensor: TensorData;
  role?: Role;
  /** Row to highlight (e.g. the query being compared). */
  highlightRow?: number;
  /** Column to highlight (e.g. the key being compared). */
  highlightColumn?: number;
}

/**
 * A small matrix with its name and shape: “Q [3 × 4]”. Row and column headers are real table
 * headers, so a screen reader announces “t₁, d2: 2” for each cell. Highlighting uses a
 * background and bold text, never colour alone; −∞ marks a masked score.
 */
export function TensorTable({ tensor, role = "neutral", highlightRow, highlightColumn }: TensorTableProps) {
  const digits = tensor.digits ?? 2;
  const style = ROLE_STYLE[role];
  const isRow = (r: number) => highlightRow === r;
  const isColumn = (c: number) => highlightColumn === c;

  return (
    <div className="flex min-w-0 flex-col gap-1">
      <p className="font-mono text-sm">
        <span className={`font-semibold ${style.text}`}>{tensor.name}</span>{" "}
        <span className="text-xs text-muted">{shapeLabel(tensor.values)}</span>
      </p>
      <table className="w-max border-collapse rounded-lg bg-canvas text-right font-mono text-xs sm:text-sm">
        <caption className="sr-only">
          {tensor.name}, {tensor.values.length} rows by {tensor.values[0]?.length ?? 0} columns
        </caption>
        <thead>
          <tr>
            <td className="px-1.5 py-1" />
            {tensor.columnLabels.map((label, c) => (
              <th
                key={c}
                scope="col"
                className={`px-2 py-1 text-[11px] font-normal ${isColumn(c) ? "font-semibold text-fg" : "text-muted"}`}
              >
                {label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {tensor.values.map((row, r) => (
            <tr key={r} className="border-t border-line/60">
              <th
                scope="row"
                className={`px-2 py-1 text-left text-[11px] font-normal ${isRow(r) ? "font-semibold text-fg" : "text-muted"}`}
              >
                {tensor.rowLabels[r]}
              </th>
              {row.map((value, c) => {
                const both = isRow(r) && isColumn(c);
                const one = isRow(r) || isColumn(c);
                return (
                  <td
                    key={c}
                    className={`px-2 py-1 tabular-nums ${
                      both
                        ? "bg-accent/40 font-semibold text-fg outline outline-1 outline-blue-300"
                        : one
                          ? "bg-accent/15 text-fg"
                          : value === -Infinity
                            ? "text-muted/70"
                            : "text-fg/85"
                    }`}
                  >
                    {formatCell(value, digits)}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
