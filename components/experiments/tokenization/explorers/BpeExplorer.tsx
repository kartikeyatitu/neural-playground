import { useId } from "react";
import { BPE_TRAINING_TEXT } from "@/content/experiments/tokenization/vocabularies";
import { displaySymbol, isPartialBytes, type BpeModel } from "@/lib/tokenization/bpe";
import type { BpeMode, BpeTrace } from "@/lib/tokenization/types";
import { showWhitespace } from "@/lib/tokenization/unicode";
import type { BpeStepTarget } from "../lab-state";
import { BUTTON, Insight, SubHeading } from "../lab-ui";

interface BpeExplorerProps {
  trace: BpeTrace;
  model: BpeModel;
  step: number;
  playing: boolean;
  onStep: (target: BpeStepTarget | number) => void;
  onPlay: () => void;
  onPause: () => void;
}

/** Start indices of the pair (left, right) in `symbols`, matched left to right without overlap. */
function pairStarts(symbols: readonly string[], left: string, right: string): number[] {
  const starts: number[] = [];
  for (let index = 0; index < symbols.length - 1; index += 1) {
    if (symbols[index] === left && symbols[index + 1] === right) {
      starts.push(index);
      index += 1;
    }
  }
  return starts;
}

function SymbolChip({ symbol, mode, tone, animate }: { symbol: string; mode: BpeMode; tone: "plain" | "merged" | "pending"; animate: boolean }) {
  const partial = isPartialBytes(symbol, mode);
  const tones = {
    plain: partial ? "border-line bg-canvas text-amber-200" : "border-line bg-canvas text-fg",
    merged: "border-accent bg-accent/20 text-fg",
    pending: "border-transparent bg-accent/10 text-fg",
  } as const;
  return (
    <span
      className={`inline-block rounded-md border px-1.5 py-0.5 font-mono text-sm whitespace-pre ${tones[tone]} ${
        animate ? "motion-safe:animate-merge-pop" : ""
      }`}
    >
      {showWhitespace(displaySymbol(symbol, mode))}
    </span>
  );
}

/**
 * Step-by-step BPE encoding: the symbol sequence, the pair that merges next, the candidate
 * pairs with their merge ranks, and the history of applied merges.
 */
export function BpeExplorer({ trace, model, step, playing, onStep, onPlay, onPause }: BpeExplorerProps) {
  const sliderId = useId();
  const { mode } = trace;
  const total = trace.steps.length;
  const sequence = step === 0 ? trace.initial : (trace.steps[step - 1]?.after ?? trace.initial);
  const lastStep = step > 0 ? trace.steps[step - 1] : undefined;
  const nextStep = trace.steps[step];
  const symbolCount = sequence.reduce((sum, chunk) => sum + chunk.length, 0);
  const show = (symbol: string) => showWhitespace(displaySymbol(symbol, mode));

  const status =
    total === 0
      ? "No learned merge applies to this text."
      : step === 0
        ? `Step 0 of ${total}: the initial ${mode === "byte" ? "bytes" : "characters"}.`
        : lastStep
          ? `Step ${step} of ${total}: merged ${show(lastStep.left)} + ${show(lastStep.right)} into ${show(lastStep.result)} (${lastStep.occurrences} ${lastStep.occurrences === 1 ? "place" : "places"}).`
          : "";

  return (
    <div className="flex flex-col gap-5">
      <div className="flex flex-col gap-3">
        <div role="toolbar" aria-label="Merge steps" className="flex flex-wrap items-center gap-2">
          <button type="button" onClick={() => onStep("start")} disabled={step === 0} className={BUTTON.secondary}>
            Reset
          </button>
          <button type="button" onClick={() => onStep("previous")} disabled={step === 0} className={BUTTON.secondary}>
            ← Previous
          </button>
          {playing ? (
            <button type="button" onClick={onPause} className={BUTTON.primary}>
              Pause
            </button>
          ) : (
            <button type="button" onClick={onPlay} disabled={total === 0} className={BUTTON.primary}>
              {step >= total && total > 0 ? "Replay" : "Play"}
            </button>
          )}
          <button type="button" onClick={() => onStep("next")} disabled={step >= total} className={BUTTON.secondary}>
            Next →
          </button>
          <button type="button" onClick={() => onStep("end")} disabled={step >= total} className={BUTTON.secondary}>
            Final tokens
          </button>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <label htmlFor={sliderId} className="text-sm text-muted">
            Merge step
          </label>
          <input
            id={sliderId}
            type="range"
            min={0}
            max={total}
            value={step}
            disabled={total === 0}
            onChange={(event) => onStep(Number(event.target.value))}
            className="w-full max-w-md accent-accent"
          />
          <span className="font-mono text-sm text-fg tabular-nums">
            {step} / {total}
          </span>
        </div>
        <p role="status" className="text-sm text-fg">
          {status}
        </p>
      </div>

      <div className="flex flex-col gap-2">
        <SubHeading>
          Sequence {step === total ? "(final)" : `after ${step} ${step === 1 ? "merge" : "merges"}`}: {symbolCount} symbols
        </SubHeading>
        <ol aria-label="Current symbol sequence, by chunk" className="flex flex-wrap gap-x-3 gap-y-2">
          {sequence.map((symbols, chunkIndex) => {
            const pending = nextStep ? pairStarts(symbols, nextStep.left, nextStep.right) : [];
            const merged = lastStep?.mergedAt[chunkIndex] ?? [];
            const parts = [];
            for (let index = 0; index < symbols.length; index += 1) {
              const symbol = symbols[index] ?? "";
              if (pending.includes(index)) {
                parts.push(
                  <span
                    key={index}
                    className="inline-flex gap-0.5 rounded-lg border border-dashed border-accent p-0.5"
                    title="Merges next"
                  >
                    <SymbolChip symbol={symbol} mode={mode} tone="pending" animate={false} />
                    <SymbolChip symbol={symbols[index + 1] ?? ""} mode={mode} tone="pending" animate={false} />
                  </span>,
                );
                index += 1;
              } else {
                const isNew = merged.includes(index);
                parts.push(
                  <SymbolChip key={`${index}-${step}`} symbol={symbol} mode={mode} tone={isNew ? "merged" : "plain"} animate={isNew} />,
                );
              }
            }
            return (
              <li key={chunkIndex} className="flex flex-wrap items-center gap-0.5 rounded-lg bg-canvas/50 p-1">
                {parts}
              </li>
            );
          })}
        </ol>
        <p className="text-xs text-muted">
          Each box is one chunk from pre-tokenization; merges never cross chunks. Solid blue: just merged. Dashed
          outline: the pair that merges next.
          {mode === "byte" && " Amber text: bytes that are only part of a character, shown in hex."}
        </p>
      </div>

      <div className="grid gap-5 lg:grid-cols-2">
        <div className="flex flex-col gap-2">
          <SubHeading>Pair candidates now</SubHeading>
          {nextStep ? (
            <>
              <table className="w-full text-left text-sm">
                <caption className="sr-only">Adjacent pairs that have a learned merge rule, lowest rank first</caption>
                <thead className="text-xs text-muted">
                  <tr>
                    <th scope="col" className="py-1 font-medium">Pair</th>
                    <th scope="col" className="py-1 font-medium">Merge rank</th>
                    <th scope="col" className="py-1 font-medium">Times here</th>
                  </tr>
                </thead>
                <tbody>
                  {nextStep.candidates.slice(0, 8).map((candidate, index) => (
                    <tr key={`${candidate.left}|${candidate.right}`} className={index === 0 ? "text-fg" : "text-muted"}>
                      <td className="py-1 font-mono whitespace-pre">
                        {show(candidate.left)} + {show(candidate.right)}
                        {index === 0 && <span className="ml-2 font-sans text-xs text-blue-300">merges next</span>}
                      </td>
                      <td className="py-1 font-mono tabular-nums">#{(candidate.rank ?? 0) + 1}</td>
                      <td className="py-1 font-mono tabular-nums">{candidate.count}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="text-xs text-muted">
                {nextStep.candidates.length} of {nextStep.distinctPairs} distinct adjacent pairs have a merge rule.
              </p>
            </>
          ) : (
            <p className="text-sm text-muted">
              {total === 0 ? "No adjacent pair here matches a learned merge rule." : "No learned merge applies any more. These are the final tokens."}
            </p>
          )}
          <Insight title="Why this pair?">
            Encoding does not count pairs in your text. It applies the merge that was learned earliest (the lowest
            rank) and repeats. Ranks come from training, where the most frequent pair in the training text was merged
            first.
          </Insight>
        </div>

        <div className="flex flex-col gap-2">
          <SubHeading>Merges applied so far</SubHeading>
          {step === 0 ? (
            <p className="text-sm text-muted">None yet. Press Next or Play.</p>
          ) : (
            <ol className="flex max-h-56 flex-col gap-1 overflow-y-auto pr-1">
              {trace.steps.slice(0, step).map((applied, index) => (
                <li key={index}>
                  <button
                    type="button"
                    onClick={() => onStep(index + 1)}
                    aria-current={index + 1 === step ? "step" : undefined}
                    className={`flex w-full flex-wrap items-center gap-2 rounded-md px-2 py-1 text-left font-mono text-sm whitespace-pre focus-visible:outline-2 focus-visible:outline-accent ${
                      index + 1 === step ? "bg-accent/10 text-fg" : "text-muted hover:bg-canvas hover:text-fg"
                    }`}
                  >
                    <span className="font-sans text-xs tabular-nums">Step {index + 1}</span>
                    {show(applied.left)} + {show(applied.right)} → <span className="text-blue-300">{show(applied.result)}</span>
                  </button>
                </li>
              ))}
            </ol>
          )}
        </div>
      </div>

      <details className="rounded-xl border border-line bg-canvas/40 px-4 py-3 text-sm">
        <summary className="cursor-pointer font-medium text-fg focus-visible:outline-2 focus-visible:outline-accent">
          Where the merge rules come from
        </summary>
        <div className="mt-3 flex flex-col gap-3 text-muted">
          <p className="leading-6">
            When this page loads, it trains BPE on the text below: it counts every adjacent pair in the training words,
            merges the most frequent pair (ties broken alphabetically) and repeats until no pair appears twice. That
            produced <span className="text-fg">{model.merges.length} merge rules</span> and a vocabulary of{" "}
            <span className="text-fg">{model.vocabulary.entries.length} entries</span>. Production tokenizers learn tens
            of thousands of merges from billions of words.
          </p>
          <pre className="max-h-48 overflow-auto rounded-lg border border-line bg-canvas p-3 font-mono text-xs leading-5 whitespace-pre-wrap text-fg">
            {BPE_TRAINING_TEXT}
          </pre>
          <p className="font-medium text-fg">First 12 merges learned</p>
          <ol className="flex flex-wrap gap-1.5">
            {model.merges.slice(0, 12).map((merge, index) => (
              <li key={index} className="rounded-md border border-line px-2 py-0.5 font-mono text-xs whitespace-pre">
                #{index + 1} {show(merge.left)} + {show(merge.right)}
              </li>
            ))}
          </ol>
        </div>
      </details>
    </div>
  );
}
