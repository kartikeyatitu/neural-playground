import { useState } from "react";
import { formatNumber } from "@/lib/embeddings/vector-math";
import { showsDraft } from "./number-draft";

interface NumberFieldProps {
  label: string;
  value: number;
  /** Receives every keystroke; the reducer ignores text that is not yet a valid number. */
  onInput: (raw: string) => void;
  /** Decimals shown when not editing (default 2; 0 for whole numbers). */
  digits?: number;
}

/**
 * A small numeric input. While focused it shows exactly what the learner typed (so "-" or "0."
 * can be typed on the way to "-0.5"); once focus leaves, it shows the stored value again.
 * No effects needed: the draft exists only during editing.
 */
export function NumberField({ label, value, onInput, digits = 2 }: NumberFieldProps) {
  const [draft, setDraft] = useState<string | null>(null);

  return (
    <input
      type="text"
      inputMode="decimal"
      autoComplete="off"
      spellCheck={false}
      aria-label={label}
      value={showsDraft(draft, value) ? draft : formatNumber(value, digits)}
      onFocus={() => setDraft(formatNumber(value, digits))}
      onChange={(event) => {
        setDraft(event.target.value);
        onInput(event.target.value);
      }}
      onBlur={() => setDraft(null)}
      className="w-20 rounded-lg border border-line bg-canvas px-2 py-1.5 text-right font-mono text-sm text-fg tabular-nums focus-visible:outline-2 focus-visible:outline-accent"
    />
  );
}
