import type { KeyboardEvent } from "react";
import { showWhitespace, spokenText } from "@/lib/tokenization/unicode";
import type { Token } from "@/lib/tokenization/types";
import { tokenColorClasses, UNKNOWN_TOKEN_CLASSES } from "./token-colors";

interface TokenChipProps {
  token: Token;
  /** Position in the token list; picks the colour and is announced to screen readers. */
  index: number;
  total: number;
  selected: boolean;
  /** Roving tab index: only one chip in the list is in the Tab order. */
  tabbable: boolean;
  onSelect: () => void;
  onKeyDown: (event: KeyboardEvent<HTMLButtonElement>) => void;
}

/** One selectable token with its ID underneath. A toggle button: Enter and Space select it. */
export function TokenChip({ token, index, total, selected, tabbable, onSelect, onKeyDown }: TokenChipProps) {
  const unknown = token.kind === "unknown";
  return (
    <button
      type="button"
      data-token-index={index}
      aria-pressed={selected}
      tabIndex={tabbable ? 0 : -1}
      onClick={onSelect}
      onKeyDown={onKeyDown}
      className={`flex flex-col items-center gap-1 rounded-lg p-0.5 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent ${
        selected ? "bg-fg/10" : ""
      }`}
    >
      <span
        aria-hidden="true"
        className={`rounded-md border px-2 py-1 font-mono text-sm whitespace-pre ${
          unknown ? UNKNOWN_TOKEN_CLASSES : tokenColorClasses(index)
        } ${selected ? "ring-2 ring-fg ring-offset-2 ring-offset-surface" : "hover:brightness-125"}`}
      >
        {showWhitespace(token.display)}
      </span>
      <span aria-hidden="true" className="font-mono text-[11px] text-muted tabular-nums">
        {token.id}
      </span>
      <span className="sr-only">
        Token {index + 1} of {total}: {unknown ? `unknown token, stands for ${spokenText(token.source)}` : spokenText(token.display)}, ID {token.id}
      </span>
    </button>
  );
}
