import { NumberField } from "@/components/experiments/shared/NumberField";
import { ROLE_STYLE, type Role } from "@/components/attention/format";

interface MatrixEditorProps {
  name: string;
  role?: Role;
  rowLabels: readonly string[];
  columnLabels: readonly string[];
  values: readonly (readonly number[])[];
  /** Receives every keystroke; the reducer ignores text that is not yet a number. */
  onInput: (row: number, column: number, raw: string) => void;
  /** Optional note under the grid, e.g. the allowed range. */
  hint?: string;
}

/**
 * An editable matrix: its name and shape, then one labelled number field per cell. Each field's
 * label names its matrix, row and column (“Wq, row d1, column c2”), so screen readers can navigate
 * it. Wider matrices scroll inside their own frame instead of widening the page.
 */
export function MatrixEditor({ name, role = "neutral", rowLabels, columnLabels, values, onInput, hint }: MatrixEditorProps) {
  const style = ROLE_STYLE[role];
  return (
    <fieldset className="flex min-w-0 flex-col gap-1.5">
      <legend className="mb-1 font-mono text-sm">
        <span className={`font-semibold ${style.text}`}>{name}</span>{" "}
        <span className="text-xs text-muted">
          [{values.length} × {values[0]?.length ?? 0}]
        </span>
      </legend>
      <div className="-mx-1 overflow-x-auto px-1 pb-1">
        <table className="border-collapse">
          <thead>
            <tr>
              <td />
              {columnLabels.map((label, c) => (
                <th key={c} scope="col" className="px-1 pb-1 text-center font-mono text-[11px] font-normal text-muted">
                  {label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {values.map((row, r) => (
              <tr key={r}>
                <th scope="row" className="pr-2 text-left font-mono text-[11px] font-normal text-muted">
                  {rowLabels[r]}
                </th>
                {row.map((value, c) => (
                  <td key={c} className="p-0.5">
                    <NumberField
                      label={`${name}, row ${rowLabels[r] ?? r}, column ${columnLabels[c] ?? c}`}
                      value={value}
                      onInput={(raw) => onInput(r, c, raw)}
                    />
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {hint && <p className="text-xs text-muted">{hint}</p>}
    </fieldset>
  );
}
