import type { RunValue } from "@/lib/tokenizer-course/runtime";
import { showWhitespace } from "@/lib/tokenization/unicode";

/** Renders one value produced by a lesson runner. */
export function RunOutput({ value }: { value: RunValue }) {
  switch (value.kind) {
    case "text":
      return (
        <span className="inline-block max-w-full rounded-md border border-line bg-canvas px-2 py-1 font-mono text-sm break-all whitespace-pre-wrap text-fg">
          {value.text === "" ? <span className="text-muted">(empty string)</span> : showWhitespace(value.text)}
        </span>
      );
    case "tokens":
      return value.tokens.length === 0 ? (
        <span className="text-sm text-muted">[] (no tokens)</span>
      ) : (
        <ol className="flex flex-wrap gap-1.5" aria-label={`${value.tokens.length} tokens`}>
          {value.tokens.map((token, index) => (
            <li
              key={index}
              className={`rounded-md border px-1.5 py-0.5 font-mono text-sm whitespace-pre ${
                token === "[UNK]" ? "border-dashed border-amber-300/70 text-amber-200" : "border-accent/50 bg-accent/10 text-fg"
              }`}
            >
              {showWhitespace(token)}
            </li>
          ))}
        </ol>
      );
    case "ids":
      return <code className="font-mono text-sm break-all text-blue-200">[{value.ids.join(", ")}]</code>;
    case "check":
      return (
        <span className={`text-sm ${value.ok ? "text-emerald-300" : "text-amber-200"}`}>
          {value.ok ? "✓ " : "✗ "}
          {value.text}
        </span>
      );
    case "table":
      return (
        <div className="max-h-72 overflow-auto rounded-lg border border-line">
          <table className="w-full text-left text-sm">
            <thead className="sticky top-0 bg-surface text-xs text-muted">
              <tr>
                {value.columns.map((column) => (
                  <th key={column} scope="col" className="px-3 py-1.5 font-medium">
                    {column}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {value.rows.length === 0 ? (
                <tr>
                  <td colSpan={value.columns.length} className="px-3 py-2 text-muted">
                    No rows.
                  </td>
                </tr>
              ) : (
                value.rows.map((row, rowIndex) => (
                  <tr key={rowIndex} className="border-t border-line/60">
                    {row.map((cell, cellIndex) => (
                      <td key={cellIndex} className="px-3 py-1.5 font-mono whitespace-pre text-fg">
                        {cell}
                      </td>
                    ))}
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      );
  }
}
