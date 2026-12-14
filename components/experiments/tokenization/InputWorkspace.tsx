import { useId, type KeyboardEvent } from "react";
import { LAB_PRESETS, MAX_INPUT_LENGTH } from "@/content/experiments/tokenization/presets";
import { textStats } from "@/lib/tokenization/unicode";
import { Panel } from "./Panel";
import { BUTTON, StatList } from "./lab-ui";

interface InputWorkspaceProps {
  draft: string;
  /** The text the lab last ran on. */
  text: string;
  onEdit: (text: string) => void;
  onRun: () => void;
  onLoadPreset: (text: string) => void;
  onClear: () => void;
  onReset: () => void;
  /** What the last run produced, so pressing Run gives visible feedback next to the button. */
  lastRun: { algorithm: string; tokens: number; unknown: number };
  /** Heading of the panel that shows the tokens, for the "jump to results" link. */
  resultsHeadingId: string;
}

/** Text editor, live counts, Run / Clear / Reset, and example presets. */
export function InputWorkspace({
  draft,
  text,
  onEdit,
  onRun,
  onLoadPreset,
  onClear,
  onReset,
  lastRun,
  resultsHeadingId,
}: InputWorkspaceProps) {
  const inputId = useId();
  const hintId = useId();
  const presetsLabelId = useId();
  const dirty = draft !== text;
  const stats = textStats(draft);

  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
      event.preventDefault();
      onRun();
    }
  };

  return (
    <Panel title="Input" headingId="lab-input-heading" description="Type your own text or load an example, then run the lab.">
      <div className="flex flex-col gap-2">
        <label htmlFor={inputId} className="text-sm font-medium text-fg">
          Text to tokenize
        </label>
        <textarea
          id={inputId}
          value={draft}
          onChange={(event) => onEdit(event.target.value)}
          onKeyDown={handleKeyDown}
          rows={3}
          maxLength={MAX_INPUT_LENGTH}
          spellCheck={false}
          placeholder="Type or paste some text…"
          aria-describedby={hintId}
          className="w-full resize-y rounded-xl border border-line bg-canvas px-3 py-2.5 font-mono text-sm leading-6 text-fg placeholder:text-muted focus-visible:outline-2 focus-visible:outline-accent"
        />
        <p id={hintId} className="text-xs text-muted">
          Up to {MAX_INPUT_LENGTH} UTF-16 units. Press Ctrl+Enter (⌘+Enter on Mac) to run.
        </p>
      </div>

      <div className="flex flex-wrap items-center gap-2">
        {/* Always enabled: a greyed-out Run after a run looked stuck, because the results appear further down. */}
        <button type="button" onClick={onRun} className={BUTTON.primary}>
          Run
        </button>
        <button type="button" onClick={onClear} disabled={draft === ""} className={BUTTON.secondary}>
          Clear
        </button>
        <button type="button" onClick={onReset} className={BUTTON.ghost}>
          Reset lab
        </button>
        <p role="status" className="text-sm text-muted">
          {dirty ? (
            <span className="text-amber-200">Edited: press Run to update the results.</span>
          ) : (
            <>
              Ran {lastRun.algorithm}: {lastRun.tokens} {lastRun.tokens === 1 ? "token" : "tokens"}
              {lastRun.unknown > 0 && `, ${lastRun.unknown} unknown`}.{" "}
              <a
                href={`#${resultsHeadingId}`}
                className="rounded text-blue-300 underline-offset-4 hover:underline focus-visible:outline-2 focus-visible:outline-accent"
              >
                Jump to the tokens ↓
              </a>
            </>
          )}
        </p>
      </div>

      <StatList
        label="Counts for the text in the editor"
        stats={[
          { label: "Characters", value: stats.codePoints, hint: "Unicode code points" },
          { label: "Words", value: stats.words },
          { label: "UTF-8 bytes", value: stats.utf8Bytes },
          { label: "JS .length", value: stats.utf16Units, hint: "UTF-16 code units" },
        ]}
      />

      <div className="flex flex-col gap-2">
        <p id={presetsLabelId} className="text-sm font-medium text-fg">
          Examples
        </p>
        <div role="group" aria-labelledby={presetsLabelId} className="grid grid-cols-2 gap-2 sm:grid-cols-4">
          {LAB_PRESETS.map((preset) => {
            const current = !dirty && text === preset.text;
            return (
              <button
                key={preset.id}
                type="button"
                aria-pressed={current}
                onClick={() => onLoadPreset(preset.text)}
                className={`flex flex-col items-start gap-0.5 rounded-lg border px-3 py-2 text-left focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent ${
                  current ? "border-accent bg-accent/10" : "border-line hover:bg-canvas"
                }`}
              >
                <span className="text-sm font-medium text-fg">{preset.label}</span>
                <span className="text-xs text-muted">{preset.focus}</span>
              </button>
            );
          })}
        </div>
      </div>
    </Panel>
  );
}
