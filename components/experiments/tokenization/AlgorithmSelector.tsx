import { useId } from "react";
import { ALGORITHMS, LIBRARY_NOTES } from "@/content/experiments/tokenization/lab-content";
import type { AlgorithmId, BpeMode } from "@/lib/tokenization/types";
import { Panel } from "./Panel";

interface AlgorithmSelectorProps {
  algorithm: AlgorithmId;
  bpeMode: BpeMode;
  onSelectAlgorithm: (algorithm: AlgorithmId) => void;
  onSelectBpeMode: (mode: BpeMode) => void;
}

const BPE_MODES: readonly { value: BpeMode; label: string; hint: string }[] = [
  { value: "character", label: "Characters", hint: "Start from Unicode characters" },
  { value: "byte", label: "Bytes (byte-level BPE)", hint: "Start from UTF-8 bytes" },
];

function radioCardClass(selected: boolean): string {
  return `flex cursor-pointer items-start gap-3 rounded-xl border px-3 py-2.5 has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-offset-2 has-[:focus-visible]:outline-accent ${
    selected ? "border-accent bg-accent/10" : "border-line hover:bg-canvas"
  }`;
}

/** Native radio groups: arrow keys move between algorithms, as learners expect. */
export function AlgorithmSelector({ algorithm, bpeMode, onSelectAlgorithm, onSelectBpeMode }: AlgorithmSelectorProps) {
  const algorithmName = useId();
  const modeName = useId();
  const info = ALGORITHMS.find((item) => item.id === algorithm);

  return (
    <Panel title="Algorithm" headingId="lab-algorithm-heading" description="Choose how the text is split into tokens.">
      <fieldset className="grid grid-cols-1 gap-2 sm:grid-cols-2">
        <legend className="sr-only">Tokenization algorithm</legend>
        {ALGORITHMS.map((item) => (
          <label key={item.id} className={radioCardClass(item.id === algorithm)}>
            <input
              type="radio"
              name={algorithmName}
              value={item.id}
              checked={item.id === algorithm}
              onChange={() => onSelectAlgorithm(item.id)}
              className="mt-1 size-4 shrink-0 accent-accent focus-visible:outline-none"
            />
            <span className="flex flex-col">
              <span className="text-sm font-medium text-fg">{item.label}</span>
              <span className="text-xs text-muted">{item.tagline}</span>
            </span>
          </label>
        ))}
      </fieldset>

      {algorithm === "bpe" && (
        <fieldset className="flex flex-col gap-2">
          <legend className="mb-2 text-sm font-medium text-fg">BPE starts from</legend>
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
            {BPE_MODES.map((mode) => (
              <label key={mode.value} className={radioCardClass(mode.value === bpeMode)}>
                <input
                  type="radio"
                  name={modeName}
                  value={mode.value}
                  checked={mode.value === bpeMode}
                  onChange={() => onSelectBpeMode(mode.value)}
                  className="mt-1 size-4 shrink-0 accent-accent focus-visible:outline-none"
                />
                <span className="flex flex-col">
                  <span className="text-sm font-medium text-fg">{mode.label}</span>
                  <span className="text-xs text-muted">{mode.hint}</span>
                </span>
              </label>
            ))}
          </div>
        </fieldset>
      )}

      {info && (
        <div className="flex flex-col gap-3 rounded-xl border border-line bg-canvas/60 px-4 py-3">
          <p className="text-sm leading-6 text-fg">{info.how}</p>
          <p className="text-sm text-muted">
            <span className="text-fg">Used by: </span>
            {info.usedBy}
          </p>
          <details className="group text-sm">
            <summary className="cursor-pointer rounded text-blue-300 hover:text-blue-200 focus-visible:outline-2 focus-visible:outline-accent">
              How this lab’s version is simplified
            </summary>
            <ul className="mt-2 flex list-disc flex-col gap-1 pl-5 text-muted">
              {info.simplifications.map((item) => (
                <li key={item}>{item}</li>
              ))}
            </ul>
          </details>
        </div>
      )}

      <ul className="flex flex-col gap-1 text-xs leading-5 text-muted">
        {LIBRARY_NOTES.map((note) => (
          <li key={note}>{note}</li>
        ))}
      </ul>
    </Panel>
  );
}
