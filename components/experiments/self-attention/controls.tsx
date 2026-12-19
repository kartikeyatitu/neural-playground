import type { ReactNode } from "react";
import { formatCell } from "@/components/attention/format";
import { BUTTON, pillClass } from "@/components/experiments/tokenization/lab-ui";

/** Preset buttons, with the selected preset's description underneath. */
export function PresetPicker({
  presets,
  current,
  onSelect,
}: {
  presets: readonly { id: string; label: string; description: string }[];
  current: string | null;
  onSelect: (id: string) => void;
}) {
  const selected = presets.find((preset) => preset.id === current);
  return (
    <div className="flex flex-col gap-2">
      <div role="group" aria-label="Examples" className="flex flex-wrap gap-2">
        {presets.map((preset) => (
          <button key={preset.id} type="button" aria-pressed={preset.id === current} onClick={() => onSelect(preset.id)} className={pillClass(preset.id === current)}>
            {preset.label}
          </button>
        ))}
      </div>
      <p className="text-xs leading-5 text-muted">{selected ? selected.description : "Edited values (not one of the examples)."}</p>
    </div>
  );
}

export function ResetButton({ onReset }: { onReset: () => void }) {
  return (
    <div>
      <button type="button" onClick={onReset} className={BUTTON.secondary}>
        Reset
      </button>
    </div>
  );
}

/** A calculation the library rejected, with its reason. */
export function ComputeError({ message }: { message: string }) {
  return (
    <p role="alert" className="rounded-xl border border-amber-400/60 bg-canvas px-4 py-3 text-sm text-amber-200">
      {message}
    </p>
  );
}

/** Arithmetic shown in a monospace box. */
export function Working({ children }: { children: ReactNode }) {
  return <p className="rounded-xl bg-canvas px-3 py-2 font-mono text-xs leading-6 break-words text-blue-300 sm:text-sm">{children}</p>;
}

/** “a·b + c·d + …”: the factors of a dot product, negatives in parentheses. The total is shown separately, from the library. */
export function dotTerms(a: readonly number[], b: readonly number[]): string {
  const factor = (value: number) => {
    const text = formatCell(value, Number.isInteger(value) ? 0 : 2);
    return value < 0 ? `(${text})` : text;
  };
  return a.map((value, i) => `${factor(value)}·${factor(b[i] ?? 0)}`).join(" + ");
}

/** One toggle per position: real token or padding (the library's convention: true = real). */
export function PaddingToggles({ labels, padding, onToggle }: { labels: readonly string[]; padding: readonly boolean[]; onToggle: (index: number) => void }) {
  return (
    <div className="flex flex-col gap-1.5">
      <p className="text-xs font-medium text-muted">Padding (press a position to switch it)</p>
      <div role="group" aria-label="Real token or padding, per position" className="flex flex-wrap gap-2">
        {padding.map((real, i) => (
          <button
            key={i}
            type="button"
            aria-pressed={!real}
            aria-label={`${labels[i] ?? i}: ${real ? "real token" : "padding"}`}
            onClick={() => onToggle(i)}
            className={`rounded-lg border px-2.5 py-1 font-mono text-xs focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent ${
              real ? "border-line text-fg hover:bg-canvas" : "border-dashed border-rose-300/70 bg-rose-500/10 text-rose-200"
            }`}
          >
            {labels[i]} {real ? "" : "[PAD]"}
          </button>
        ))}
      </div>
    </div>
  );
}
