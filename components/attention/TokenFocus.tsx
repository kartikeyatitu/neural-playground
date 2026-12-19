"use client";

import { useId, useState } from "react";
import { Figure } from "./Figure";
import { percent } from "./format";

interface TokenFocusProps {
  caption: string;
  variants: readonly { label: string; tokens: readonly string[]; focus: number; weights: readonly number[] }[];
  note: string;
}

/**
 * How one token's attention is spread over a sentence, for several sentences the reader switches
 * between. Each token shows a bar and a percentage. Used only with hand-made illustrative
 * weights; the note says so.
 */
export function TokenFocus({ caption, variants, note }: TokenFocusProps) {
  const [index, setIndex] = useState(0);
  const name = useId();
  const variant = variants[index] ?? variants[0];
  if (!variant) return null;
  const focusToken = variant.tokens[variant.focus] ?? "";

  return (
    <Figure caption={caption} note={note}>
      <fieldset className="flex flex-col gap-2">
        <legend className="mb-1 text-xs font-medium tracking-wide text-muted uppercase">Sentence</legend>
        {variants.map((option, i) => (
          <label key={option.label} className="flex cursor-pointer items-start gap-2 text-sm text-fg">
            <input
              type="radio"
              name={name}
              checked={i === index}
              onChange={() => setIndex(i)}
              className="mt-1 accent-blue-500"
            />
            <span>{option.label}</span>
          </label>
        ))}
      </fieldset>

      <p className="text-sm text-muted" aria-live="polite">
        Attention from <span className="font-mono text-blue-300">“{focusToken}”</span> (illustrative):
      </p>
      <ol className="flex flex-wrap gap-x-1.5 gap-y-3">
        {variant.tokens.map((token, i) => {
          const weight = variant.weights[i] ?? 0;
          const isFocus = i === variant.focus;
          return (
            <li key={i} className="flex w-16 flex-col items-center gap-1 sm:w-20">
              <span className="flex h-12 w-full items-end justify-center rounded-md bg-canvas" aria-hidden="true">
                <span className="block w-3/5 rounded-t bg-accent" style={{ height: `${Math.max(weight * 100, 2)}%` }} />
              </span>
              <span
                className={`w-full truncate rounded-md px-1 py-0.5 text-center font-mono text-xs ${
                  isFocus ? "border border-blue-300 text-blue-300" : "text-fg"
                }`}
              >
                {token}
              </span>
              <span className="font-mono text-[11px] text-muted">
                {percent(weight)}
                <span className="sr-only">{isFocus ? " (the focus token itself)" : ""}</span>
              </span>
            </li>
          );
        })}
      </ol>
    </Figure>
  );
}
