import { useMemo } from "react";
import { tokenize } from "@/lib/tokenization/lab";
import type { TokenizationResult } from "@/lib/tokenization/types";
import { formatCodePoint, showWhitespace } from "@/lib/tokenization/unicode";
import { Insight, SubHeading } from "../lab-ui";

interface CharacterExplorerProps {
  result: TokenizationResult;
}

const MAX_CELLS = 200;

/** Character-level: one token per code point, and the sequence-length trade-off. */
export function CharacterExplorer({ result }: CharacterExplorerProps) {
  const wordCount = useMemo(() => tokenize(result.input, "word").tokens.length, [result.input]);
  const characterCount = result.tokens.length;
  const ratio = wordCount === 0 ? null : characterCount / wordCount;

  return (
    <div className="flex flex-col gap-5">
      <div className="flex flex-col gap-2">
        <SubHeading>Character boundaries</SubHeading>
        {characterCount === 0 ? (
          <p className="text-sm text-muted">Run the lab with some text to see its characters.</p>
        ) : (
          <ol aria-label="Characters with code points and token IDs" className="flex flex-wrap gap-1">
            {result.tokens.slice(0, MAX_CELLS).map((token, index) => (
              <li
                key={index}
                className={`flex min-w-12 flex-col items-center gap-0.5 rounded-md border px-1.5 py-1 ${
                  token.kind === "unknown" ? "border-dashed border-amber-300/70" : "border-line bg-canvas"
                }`}
              >
                <span className="font-mono text-base whitespace-pre text-fg">{showWhitespace(token.source)}</span>
                <span className="font-mono text-[10px] text-muted">{formatCodePoint(token.source)}</span>
                <span className={`font-mono text-[11px] tabular-nums ${token.kind === "unknown" ? "text-amber-200" : "text-blue-300"}`}>
                  {token.kind === "unknown" ? token.text : token.id}
                </span>
              </li>
            ))}
          </ol>
        )}
        {characterCount > MAX_CELLS && <p className="text-xs text-muted">Showing the first {MAX_CELLS} characters.</p>}
        <p className="text-xs text-muted">Each cell: the character, its Unicode code point, and its token ID.</p>
      </div>

      <div className="flex flex-col gap-3 rounded-xl border border-line bg-canvas/40 p-4">
        <SubHeading>Sequence length for your text</SubHeading>
        <dl className="flex flex-col gap-2">
          {[
            { label: "Character-level", value: characterCount },
            { label: "Word-level", value: wordCount },
          ].map((row) => (
            <div key={row.label} className="grid grid-cols-[8rem_minmax(0,1fr)_3rem] items-center gap-3">
              <dt className="text-sm text-muted">{row.label}</dt>
              <dd className="h-3 overflow-hidden rounded-full bg-line">
                <div
                  className="h-full rounded-full bg-accent"
                  style={{ width: `${Math.max(characterCount, wordCount) === 0 ? 0 : (row.value / Math.max(characterCount, wordCount)) * 100}%` }}
                />
              </dd>
              <dd className="text-right font-mono text-sm text-fg tabular-nums">{row.value}</dd>
            </div>
          ))}
        </dl>
        {ratio !== null && (
          <p className="text-sm text-muted">
            Character-level needs <span className="text-fg">{ratio.toFixed(1)}×</span> as many tokens as word-level
            for this text.
          </p>
        )}
      </div>

      <div className="grid gap-3 md:grid-cols-2">
        <Insight title="The trade-off">
          A character vocabulary is small (this one has {result.vocabulary.entries.length} entries), and any text in
          its scripts can be written with it. But sequences get long, and a model’s attention cost grows with
          sequence length.
        </Insight>
        <Insight title="A “character” is not always one symbol">
          This tokenizer splits by Unicode code point. Emoji with a skin tone, flags and many Hindi syllables are
          several code points, so one visible character can become several tokens. See Characters &amp; bytes below.
        </Insight>
      </div>
    </div>
  );
}
