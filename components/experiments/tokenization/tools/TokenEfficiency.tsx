import { useMemo } from "react";
import { NORMALIZATION_LABELS, PRE_TOKENIZATION_LABELS } from "@/content/experiments/tokenization/lab-content";
import { compareTokenizers } from "@/lib/tokenization/lab";
import type { AlgorithmId, BpeMode } from "@/lib/tokenization/types";
import { BUTTON, PlainChip } from "../lab-ui";

interface TokenEfficiencyProps {
  text: string;
  currentConfigId: string;
  onExplore: (algorithm: AlgorithmId, mode: BpeMode) => void;
}

const MAX_PIECES = 40;

/** The same text through every educational configuration, side by side: counts and the tokens themselves. */
export function TokenEfficiency({ text, currentConfigId, onExplore }: TokenEfficiencyProps) {
  const rows = useMemo(() => compareTokenizers(text), [text]);
  const most = Math.max(1, ...rows.map((row) => row.tokens));

  if (text.length === 0) {
    return <p className="text-sm text-muted">Run the lab with some text to compare tokenizers.</p>;
  }

  return (
    <div className="flex flex-col gap-4">
      <p className="text-sm leading-6 text-muted">
        Your text, run through all six of the lab’s configurations, with each one’s tokens. The vocabularies are tiny, so compare the
        patterns, not the exact numbers: production tokenizers produce fewer tokens and almost no unknowns.
      </p>
      <ul className="flex flex-col gap-3">
        {rows.map((row) => {
          const current = row.config.id === currentConfigId;
          return (
            <li
              key={row.config.id}
              className={`flex flex-col gap-2 rounded-xl border p-3 ${current ? "border-accent bg-accent/5" : "border-line"}`}
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <p className="text-sm font-medium text-fg">
                  {row.config.label}
                  {current && <span className="ml-2 text-xs font-normal text-blue-300">selected</span>}
                </p>
                {!current && (
                  <button
                    type="button"
                    onClick={() => onExplore(row.config.algorithm, row.config.id === "bpe-byte" ? "byte" : "character")}
                    className={BUTTON.ghost}
                  >
                    Explore {row.config.label}
                  </button>
                )}
              </div>
              <div className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-3">
                <div className="h-3 overflow-hidden rounded-full bg-line" aria-hidden="true">
                  <div className="h-full rounded-full bg-accent" style={{ width: `${(row.tokens / most) * 100}%` }} />
                </div>
                <p className="font-mono text-sm text-fg tabular-nums">
                  {row.tokens} {row.tokens === 1 ? "token" : "tokens"}
                </p>
              </div>
              <ul aria-label={`${row.config.label} tokens`} className="flex flex-wrap gap-1">
                {row.pieces.slice(0, MAX_PIECES).map((piece, index) => (
                  <li key={index}>
                    <PlainChip text={piece} tone={/^(\[UNK\]|<unk>)$/.test(piece) ? "unknown" : "neutral"} />
                  </li>
                ))}
                {row.pieces.length > MAX_PIECES && (
                  <li className="self-center text-xs text-muted">…and {row.pieces.length - MAX_PIECES} more</li>
                )}
              </ul>
              <p className="text-xs leading-5 text-muted">
                {row.unknown > 0 ? (
                  <span className="text-amber-200">{`${row.unknown} unknown · `}</span>
                ) : (
                  "No unknown tokens · "
                )}
                vocabulary {row.vocabularySize} entries · {NORMALIZATION_LABELS[row.config.normalization]}{" "}
                {PRE_TOKENIZATION_LABELS[row.config.preTokenization]}
              </p>
            </li>
          );
        })}
      </ul>
    </div>
  );
}
