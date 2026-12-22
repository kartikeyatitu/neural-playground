"use client";

import { useId, useReducer } from "react";
import { CopyButton } from "@/components/implement/shared/CopyButton";
import { RichText } from "@/components/learn/lesson/RichText";
import { SECTION_TONES } from "@/components/prompting/palette";
import { PROMPT_SECTION_HEADINGS, SECTION_PURPOSE, textStats, type PromptSectionId } from "@/lib/prompting/prompt-builder";
import { PRESET_OPTIONS, PROMPT_SECTION_IDS, deriveView, initialPromptState, promptBuilderReducer, type PromptBuilderAction, type PromptBuilderState } from "@/lib/prompting/prompt-builder-state";

const LABELS: Record<PromptSectionId, string> = {
  role: "Role",
  task: "Task",
  context: "Context",
  constraints: "Constraints",
  examples: "Examples",
  outputFormat: "Output format",
};

// #region section-editor
/** One controlled textarea: React owns the value, and every keystroke dispatches an edit. */
function SectionEditor({ id, state, dispatch }: { id: PromptSectionId; state: PromptBuilderState; dispatch: (action: PromptBuilderAction) => void }) {
  const inputId = useId();
  const text = state.sections[id];
  const included = !state.excluded.includes(id);
  const empty = text.trim() === "";
  const tone = SECTION_TONES[id];

  return (
    <div className={`flex flex-col gap-2 rounded-xl border-l-4 bg-canvas/40 p-3 ${tone.border} ${included ? "" : "border-dashed opacity-70"}`}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <label htmlFor={inputId} className={`font-mono text-xs font-semibold ${tone.text}`}>
          {PROMPT_SECTION_HEADINGS[id]}
          <span className="ml-2 font-sans font-normal text-muted">{LABELS[id]}</span>
        </label>
        <label className="flex cursor-pointer items-center gap-2 rounded-md text-xs text-muted has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-accent">
          <input
            type="checkbox"
            checked={included}
            onChange={() => dispatch({ type: "toggle", id })}
            className="size-4 accent-accent focus-visible:outline-none"
          />
          Include<span className="sr-only"> {LABELS[id]}</span>
        </label>
      </div>
      <textarea
        id={inputId}
        value={text}
        onChange={(event) => dispatch({ type: "edit", id, text: event.target.value })}
        rows={id === "context" || id === "examples" ? 4 : 2}
        placeholder={SECTION_PURPOSE[id].adds}
        aria-describedby={`${inputId}-status`}
        className="field-sizing-content min-h-16 w-full resize-y rounded-lg border border-line bg-canvas px-3 py-2 font-mono text-sm leading-6 text-fg placeholder:font-sans placeholder:text-muted/70 focus-visible:outline-2 focus-visible:outline-accent"
      />
      <p id={`${inputId}-status`} className="text-xs text-muted">
        {textStats(text).characters} characters
        {!included ? " · switched off: left out of the prompt" : empty ? " · empty: left out of the prompt" : ""}
      </p>
    </div>
  );
}
// #endregion

export function PromptBuilderLab() {
// #region prompt-use-reducer
  const [state, dispatch] = useReducer(promptBuilderReducer, "sql", initialPromptState);
  const view = deriveView(state); // derived on every render: never stored, so it can never be stale
// #endregion
  const presetName = useId();

  return (
    <div className="flex flex-col gap-8">
      <section id="builder" aria-labelledby="builder-heading" className="flex scroll-mt-24 flex-col gap-4">
        <div className="flex flex-col gap-1">
          <h3 id="builder-heading" className="text-lg font-semibold text-fg">
            Prompt Builder
          </h3>
          <p className="text-sm text-muted">Edit any component, switch components off, and watch the assembled prompt change.</p>
        </div>

        <fieldset className="flex flex-col gap-2">
          <legend className="mb-1 text-sm font-medium text-fg">Example</legend>
          <div className="grid gap-2 sm:grid-cols-3">
            {PRESET_OPTIONS.map((preset) => (
              <label
                key={preset.id}
                className={`flex cursor-pointer flex-col gap-0.5 rounded-xl border px-3 py-2 has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-accent ${
                  state.presetId === preset.id ? "border-accent bg-accent/10" : "border-line hover:bg-canvas"
                }`}
              >
                <span className="flex items-center gap-2 text-sm font-medium text-fg">
                  <input
                    type="radio"
                    name={presetName}
                    checked={state.presetId === preset.id}
                    onChange={() => dispatch({ type: "preset", presetId: preset.id })}
                    className="size-4 accent-accent focus-visible:outline-none"
                  />
                  {preset.label}
                </span>
                <span className="text-xs text-muted">{preset.description}</span>
              </label>
            ))}
          </div>
          <p className="text-xs text-muted">Choosing an example replaces your edits with that example.</p>
        </fieldset>

        <div className="grid gap-6 lg:grid-cols-2 lg:items-start">
          <div className="flex flex-col gap-3">
            {PROMPT_SECTION_IDS.map((id) => (
              <SectionEditor key={id} id={id} state={state} dispatch={dispatch} />
            ))}
          </div>

          <div className="flex flex-col gap-3 lg:sticky lg:top-20">
            <div className="flex flex-col overflow-hidden rounded-xl border border-line bg-canvas">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line px-3 py-2">
                <h4 className="text-sm font-medium text-fg">Assembled prompt</h4>
                <div className="flex items-center gap-1">
                  <CopyButton text={view.prompt} label="Copy prompt" />
                  <button
                    type="button"
                    onClick={() => dispatch({ type: "reset" })}
                    className="rounded-md px-2 py-0.5 text-xs text-muted hover:bg-surface hover:text-fg focus-visible:outline-2 focus-visible:outline-accent"
                  >
                    Reset to example
                  </button>
                </div>
              </div>
              <pre tabIndex={0} aria-label="Assembled prompt" className="max-h-[28rem] overflow-auto p-3 font-mono text-[13px] leading-6 whitespace-pre-wrap text-fg focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-accent">
                {view.included.length === 0 ? (
                  <span className="text-muted">(empty: every component is empty or switched off)</span>
                ) : (
                  view.included.map((section, i) => (
                    <span key={section.id} className={`block border-l-2 pl-2 ${SECTION_TONES[section.id].border} ${i > 0 ? "mt-6" : ""}`}>
                      <span className={SECTION_TONES[section.id].text}>{section.heading}</span>
                      {"\n"}
                      {section.content}
                    </span>
                  ))
                )}
              </pre>
              <p className="border-t border-line px-3 py-2 text-xs text-muted" aria-live="polite">
                <span className="font-mono text-fg">{view.stats.characters}</span> characters · <span className="font-mono text-fg">{view.stats.lines}</span> lines ·{" "}
                <span className="font-mono text-fg">{view.includedCount}</span> of 6 components
              </p>
            </div>
            <p className="text-xs leading-5 text-muted">
              Characters are Unicode code points of the exact text that Copy puts on the clipboard (one emoji counts as 1; some composed emoji count as several). They are not
              tokens: a token count depends on a particular model&apos;s tokenizer, so none is shown.
            </p>
            {view.issues.length > 0 && (
              <ul className="flex flex-col gap-1.5" aria-label="Prompt checks">
                {view.issues.map((issue) => (
                  <li
                    key={`${issue.code}-${issue.section ?? ""}`}
                    className={`rounded-lg border-l-2 px-3 py-1.5 text-sm ${issue.severity === "error" ? "border-rose-400 bg-rose-400/5" : "border-amber-400 bg-amber-400/5"}`}
                  >
                    <span className={issue.severity === "error" ? "font-medium text-rose-300" : "font-medium text-amber-300"}>{issue.severity === "error" ? "Error: " : "Warning: "}</span>
                    <span className="text-fg">{issue.message}</span>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
      </section>

      <section id="ablation" aria-labelledby="ablation-heading" className="flex scroll-mt-24 flex-col gap-4">
        <div className="flex flex-col gap-1">
          <h3 id="ablation-heading" className="text-lg font-semibold text-fg">
            Ablation: complete versus modified prompt
          </h3>
          <p className="text-sm text-muted">
            Switch components off with their Include boxes above. The left column is every non-empty component; the right column is the prompt you have now.
          </p>
        </div>

        {view.removed.length === 0 ? (
          <p className="rounded-xl border border-dashed border-line px-4 py-3 text-sm text-muted">No component with text is switched off, so the two prompts are identical. Untick “Include” on a component to compare.</p>
        ) : (
          <>
            <div className="grid gap-4 md:grid-cols-2">
              {(
                [
                  ["Complete prompt", view.ablation.complete, false],
                  ["Modified prompt", view.ablation.modified, true],
                ] as const
              ).map(([title, text, modified]) => (
                <div key={title} className="flex min-w-0 flex-col gap-2">
                  <h4 className="flex flex-wrap items-baseline justify-between gap-2 text-sm font-medium text-fg">
                    {title}
                    <span className="font-mono text-xs font-normal text-muted">{textStats(text).characters} characters</span>
                  </h4>
                  <ol className="flex flex-col gap-1.5">
                    {[...view.ablation.kept, ...view.ablation.removed]
                      .sort((a, b) => PROMPT_SECTION_IDS.indexOf(a.id) - PROMPT_SECTION_IDS.indexOf(b.id))
                      .map((section) => {
                        const gone = modified && view.removed.some((r) => r.section.id === section.id);
                        return (
                          <li key={section.id} className={`rounded-lg border-l-4 px-3 py-1.5 ${SECTION_TONES[section.id].border} ${gone ? "border-dashed opacity-70" : SECTION_TONES[section.id].bg}`}>
                            <p className={`font-mono text-xs font-semibold ${SECTION_TONES[section.id].text}`}>
                              {section.heading}
                              {gone && <span className="ml-2 font-sans font-normal text-rose-300">removed</span>}
                            </p>
                            <p className={`font-mono text-[13px] break-words whitespace-pre-wrap ${gone ? "text-muted line-through" : "text-fg"}`}>{section.content}</p>
                          </li>
                        );
                      })}
                  </ol>
                </div>
              ))}
            </div>
            <div className="flex flex-col gap-2">
              <h4 className="text-sm font-medium text-fg">What the modified prompt leaves open</h4>
              <ul className="flex flex-col gap-2">
                {view.removed.map(({ section, leftOpen }) => (
                  <li key={section.id} className={`rounded-lg border-l-4 bg-canvas/40 px-3 py-2 text-sm leading-6 ${SECTION_TONES[section.id].border}`}>
                    <span className={`font-mono text-xs font-semibold ${SECTION_TONES[section.id].text}`}>Without {section.heading}: </span>
                    <span className="text-fg">
                      <RichText text={leftOpen} />
                    </span>
                  </li>
                ))}
              </ul>
            </div>
          </>
        )}
      </section>
    </div>
  );
}
