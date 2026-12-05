import type { KeyboardEvent } from "react";
import type { TokenizationResult } from "@/lib/tokenization/types";
import { codePointsOf } from "@/lib/tokenization/unicode";
import { Badge, Panel } from "./Panel";
import { TokenChip } from "./TokenChip";
import { EmptyState, StatList } from "./lab-ui";

interface TokenOutputProps {
  result: TokenizationResult;
  selectedIndex: number | null;
  onSelect: (index: number) => void;
}

/** Arrow keys, Home and End move focus between chips; only one chip is in the Tab order. */
function moveFocus(event: KeyboardEvent<HTMLButtonElement>, index: number, total: number) {
  const targets: Record<string, number> = {
    ArrowRight: index + 1,
    ArrowDown: index + 1,
    ArrowLeft: index - 1,
    ArrowUp: index - 1,
    Home: 0,
    End: total - 1,
  };
  const target = targets[event.key];
  if (target === undefined) return;
  event.preventDefault();
  const next = Math.min(Math.max(target, 0), total - 1);
  const list = event.currentTarget.closest("[data-token-list]");
  list?.querySelector<HTMLButtonElement>(`[data-token-index="${next}"]`)?.focus();
}

/** The tokens for the current text and algorithm. Selecting one opens it in the inspector. */
export function TokenOutput({ result, selectedIndex, onSelect }: TokenOutputProps) {
  const { tokens } = result;
  const characters = codePointsOf(result.input).length;
  const tabbableIndex = selectedIndex ?? 0;

  return (
    <Panel
      title="Tokens"
      headingId="lab-tokens-heading"
      aside={<Badge>Educational vocabulary</Badge>}
      description={`${result.config.label}. Select a token to inspect it; use the arrow keys to move between tokens.`}
    >
      {tokens.length === 0 ? (
        <EmptyState title="No tokens yet.">Type some text above and press Run.</EmptyState>
      ) : (
        <>
          <div role="group" aria-label="Tokens" data-token-list className="flex flex-wrap gap-x-1 gap-y-2">
            {tokens.map((token, index) => (
              <TokenChip
                key={index}
                token={token}
                index={index}
                total={tokens.length}
                selected={selectedIndex === index}
                tabbable={index === tabbableIndex}
                onSelect={() => onSelect(index)}
                onKeyDown={(event) => moveFocus(event, index, tokens.length)}
              />
            ))}
          </div>
          <p className="text-xs text-muted">
            ␣ space · ↵ newline · ▁ word boundary (SentencePiece) · ## continues a word (WordPiece) · dashed chips are
            unknown tokens. Numbers under each chip are token IDs.
          </p>
        </>
      )}

      <StatList
        label="Token statistics"
        stats={[
          { label: "Tokens", value: tokens.length },
          { label: "Unknown tokens", value: result.unknownCount },
          {
            label: "Characters per token",
            value: tokens.length === 0 ? "–" : (characters / tokens.length).toFixed(1),
          },
          { label: "Vocabulary size", value: result.vocabulary.entries.length },
        ]}
      />
    </Panel>
  );
}
