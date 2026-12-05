import { useId, useState } from "react";
import type { TokenizationResult, VocabularyEntry } from "@/lib/tokenization/types";
import { showWhitespace } from "@/lib/tokenization/unicode";
import { pillClass } from "../lab-ui";

const MAX_ROWS = 80;

const KIND_LABELS: Record<VocabularyEntry["kind"], string> = {
  special: "Special",
  base: "Base symbol",
  merge: "Merge result",
  word: "Word",
  subword: "Subword",
  continuation: "Continuation (##)",
  character: "Character",
};

function missingMessage(result: TokenizationResult, query: string): string {
  const { algorithm, unknownToken } = result.config;
  if (algorithm === "word") return `As a word, “${query}” would become ${unknownToken ?? "unknown"}.`;
  if (algorithm === "character") return `Each character of “${query}” is looked up on its own; characters outside the vocabulary become ${unknownToken ?? "unknown"}.`;
  if (unknownToken === null) return `The tokenizer would build “${query}” from smaller entries, down to single bytes if necessary.`;
  return `The tokenizer would build “${query}” from smaller entries, or use ${unknownToken} if none fit.`;
}

/** Search the current tokenizer's vocabulary and see which entries the current text uses. */
export function VocabularyExplorer({ result }: { result: TokenizationResult }) {
  const searchId = useId();
  const resultId = useId();
  const [query, setQuery] = useState("");
  const [usedOnly, setUsedOnly] = useState(false);

  const usedIds = result.tokens.map((token) => token.id);
  const needle = query.toLowerCase();
  const matches = result.vocabulary.entries.filter((entry) => {
    if (usedOnly && !usedIds.includes(entry.id)) return false;
    if (needle === "") return true;
    return entry.display.toLowerCase().includes(needle) || String(entry.id) === query.trim();
  });
  const exact = query === "" ? undefined : result.vocabulary.entries.find((entry) => entry.display === query);

  return (
    <div className="flex flex-col gap-4">
      <p className="text-sm leading-6 text-muted">
        The vocabulary is the fixed list of every token the {result.config.label} tokenizer can output. A token’s ID is
        simply its position in this list. This lab’s list has{" "}
        <span className="text-fg">{result.vocabulary.entries.length} entries</span>; production vocabularies have
        30,000 to 200,000+.
      </p>

      <div className="flex flex-wrap items-end gap-3">
        <div className="flex min-w-0 flex-1 flex-col gap-1.5">
          <label htmlFor={searchId} className="text-sm font-medium text-fg">
            Search entries or IDs
          </label>
          <input
            id={searchId}
            type="search"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            spellCheck={false}
            placeholder="e.g. token, ##s, ▁the, 42"
            aria-describedby={resultId}
            className="w-full rounded-lg border border-line bg-canvas px-3 py-2 font-mono text-sm text-fg placeholder:text-muted focus-visible:outline-2 focus-visible:outline-accent"
          />
        </div>
        <button type="button" aria-pressed={usedOnly} onClick={() => setUsedOnly((value) => !value)} className={pillClass(usedOnly)}>
          Only entries used by your text
        </button>
      </div>

      <p id={resultId} role="status" className="text-sm text-muted">
        {query !== "" &&
          (exact ? (
            <>
              <span className="font-mono text-fg">“{showWhitespace(query)}”</span> is entry{" "}
              <span className="font-mono text-fg">#{exact.id}</span>, so it maps to ID {exact.id}.{" "}
            </>
          ) : (
            <>
              <span className="font-mono text-fg">“{showWhitespace(query)}”</span> is not an entry. {missingMessage(result, query)}{" "}
            </>
          ))}
        {matches.length} {matches.length === 1 ? "entry matches" : "entries match"}
        {matches.length > MAX_ROWS ? `; showing the first ${MAX_ROWS}.` : "."}
      </p>

      <div className="max-h-96 overflow-auto rounded-xl border border-line">
        <table className="w-full min-w-[28rem] text-left text-sm">
          <caption className="sr-only">Vocabulary entries</caption>
          <thead className="sticky top-0 bg-surface text-xs text-muted">
            <tr className="border-b border-line">
              <th scope="col" className="px-3 py-2 font-medium">ID</th>
              <th scope="col" className="px-3 py-2 font-medium">Entry</th>
              <th scope="col" className="px-3 py-2 font-medium">Kind</th>
              <th scope="col" className="px-3 py-2 font-medium">Details</th>
            </tr>
          </thead>
          <tbody>
            {matches.slice(0, MAX_ROWS).map((entry) => {
              const used = usedIds.includes(entry.id);
              return (
                <tr key={entry.id} className={`border-b border-line/60 last:border-0 ${used ? "bg-accent/10" : ""}`}>
                  <td className="px-3 py-1.5 font-mono text-muted tabular-nums">{entry.id}</td>
                  <td className="px-3 py-1.5 font-mono whitespace-pre text-fg">
                    {showWhitespace(entry.display)}
                    {used && <span className="ml-2 font-sans text-xs text-blue-300">used</span>}
                  </td>
                  <td className="px-3 py-1.5 text-muted">{KIND_LABELS[entry.kind]}</td>
                  <td className="px-3 py-1.5 text-xs text-muted">
                    {entry.score !== undefined ? `log probability ${entry.score}` : (entry.note ?? "")}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
