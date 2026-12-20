"use client";

import { useMemo, type Dispatch } from "react";
import { percent } from "@/components/attention/format";
import { ComputeError, ResetButton } from "@/components/experiments/self-attention/controls";
import { NumberField } from "@/components/experiments/shared/NumberField";
import { Badge, Panel } from "@/components/experiments/tokenization/Panel";
import { BUTTON, Insight, StatList } from "@/components/experiments/tokenization/lab-ui";
import { OptionGroup, PresetPicker } from "@/components/experiments/multi-head-attention/lab-ui";
import { Distribution, LlmFigureSwitch, TONES } from "@/components/llm/LlmFigureSwitch";
import { GroupedTensor, Scroll } from "@/components/multi-head/ui";
import { FIG_LATENCY } from "@/content/llm-inference/lesson-figures";
import type { TensorData } from "@/content/lessons/types";
import type { GenerationResult } from "@/lib/inference/generate";
import type { TimelineModel } from "@/lib/inference/cost";
import {
  LOGIT_PRESETS,
  MODEL_PRESETS,
  PENALTIES,
  PRECISIONS,
  PROMPTS,
  TEMPERATURES,
  VOCAB,
  cacheView,
  filterView,
  loopView,
  penaltyView,
  performanceView,
  softmaxView,
  strategyView,
  type CacheAction,
  type CacheState,
  type FilterAction,
  type FilterState,
  type LoopAction,
  type LoopState,
  type PenaltyAction,
  type PenaltyState,
  type PerformanceAction,
  type PerformanceState,
  type PromptId,
  type SoftmaxAction,
  type SoftmaxState,
  type StrategyAction,
  type StrategyState,
} from "./state";

const fixed = (v: number, d = 3) => (Number.isFinite(v) ? v.toFixed(d).replace("-", "−") : String(v));
const big = (v: number) => (v >= 1e12 ? `${(v / 1e12).toFixed(2)} T` : v >= 1e9 ? `${(v / 1e9).toFixed(2)} G` : v >= 1e6 ? `${(v / 1e6).toFixed(2)} M` : v.toLocaleString("en-US"));
const bytes = (b: number) => (b >= 1024 ** 3 ? `${(b / 1024 ** 3).toFixed(2)} GiB` : b >= 1024 ** 2 ? `${(b / 1024 ** 2).toFixed(1)} MiB` : b >= 1024 ? `${(b / 1024).toFixed(1)} KiB` : `${b} B`);
const word = (id: number) => VOCAB[id] ?? "?";
const tensor = (name: string, values: readonly (readonly number[])[], rows: readonly string[], cols: readonly string[], digits = 2): TensorData => ({ name, values, rowLabels: rows, columnLabels: cols, digits });
const PROMPT_OPTIONS = PROMPTS.map((p) => ({ value: p.id as PromptId, label: p.label }));
const TEMP_OPTIONS = TEMPERATURES.map((t) => ({ value: t as number, label: `T = ${t}` }));
const TOP_P_OPTIONS = [0.5, 0.75, 0.9, 1].map((p) => ({ value: p, label: p === 1 ? "off (p = 1)" : `p = ${p}` }));

/** A row of token chips; the generated part is tinted, the current token outlined. */
function TokenChips({ tokens, promptLength, current, label }: { tokens: readonly string[]; promptLength: number; current?: number; label: string }) {
  return (
    <ol className="flex flex-wrap gap-1.5" aria-label={label}>
      {tokens.map((t, i) => (
        <li
          key={i}
          className={`rounded-md border px-2 py-1 font-mono text-sm ${i === current ? "border-emerald-400 bg-emerald-400/15 text-emerald-200" : i >= promptLength ? "border-sky-500/50 bg-sky-500/10 text-sky-200" : "border-line bg-canvas text-fg"}`}
        >
          {t}
        </li>
      ))}
    </ol>
  );
}
const runWords = (run: GenerationResult) => [...run.prompt, ...run.generated].map(word);

// ── 1. Logits, softmax and temperature ──────────────────────────────────────────

export function SoftmaxExplorer({ state, dispatch }: { state: SoftmaxState; dispatch: Dispatch<SoftmaxAction> }) {
  const view = useMemo(() => softmaxView(state), [state]);
  return (
    <div className="flex flex-col gap-6">
      <Panel title="1. Logits" headingId="li-sm-logits" description="One logit per vocabulary word. Values beyond ±2000 are clamped; text that is not yet a number is ignored.">
        <PresetPicker presets={LOGIT_PRESETS} current={state.preset} onSelect={(id) => dispatch({ type: "preset", id })} />
        <div className="grid grid-cols-3 gap-x-3 gap-y-2 sm:grid-cols-4 lg:grid-cols-6">
          {state.logits.map((z, i) => (
            <label key={i} className="flex flex-col gap-0.5 font-mono text-xs text-muted">
              {word(i)}
              <NumberField label={`Logit of ${word(i)}`} value={z} onInput={(raw) => dispatch({ type: "edit", index: i, raw })} />
            </label>
          ))}
        </div>
        <OptionGroup label="Temperature" options={TEMP_OPTIONS} value={state.temperature} onChange={(value) => dispatch({ type: "temperature", value })} />
        <ResetButton onReset={() => dispatch({ type: "reset" })} />
      </Panel>
      {!view.ok ? (
        <ComputeError message={view.message} />
      ) : (
        <>
          <Panel title="2. Stable softmax, step by step" headingId="li-sm-steps" description={`max z = ${fixed(view.value.max, 2)} is subtracted first, so every exponent is ≤ 0. Σ exp = ${fixed(view.value.total, 4)}.`}>
            <Scroll label="Softmax working">
              <table className="w-max border-collapse text-right font-mono text-xs">
                <thead>
                  <tr className="text-muted">
                    {["token", "z", "z − max", "exp(z − max)", "p (T = 1)", `z / ${state.temperature}`, `p (T = ${state.temperature})`].map((h, column) => (
                      <th key={column} scope="col" className="px-2 py-1 font-normal">
                        {h}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {state.logits.map((z, i) => (
                    <tr key={i} className="border-t border-line">
                      <th scope="row" className="px-2 py-1 text-left font-normal text-fg">
                        {word(i)}
                      </th>
                      <td className="px-2 py-1">{fixed(z, 2)}</td>
                      <td className="px-2 py-1 text-muted">{fixed(view.value.shifted[i] ?? 0, 2)}</td>
                      <td className="px-2 py-1 text-sky-300">{fixed(view.value.exps[i] ?? 0, 4)}</td>
                      <td className="px-2 py-1 text-rose-300">{percent(view.value.p1[i] ?? 0)}</td>
                      <td className="px-2 py-1 text-muted">{fixed(view.value.scaled[i] ?? 0, 2)}</td>
                      <td className="px-2 py-1 text-emerald-300">{percent(view.value.pT[i] ?? 0)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Scroll>
          </Panel>
          <Panel title="3. The distribution at this temperature" headingId="li-sm-dist" aside={<Badge>{`entropy ${fixed(view.value.entropyT, 2)} bits`}</Badge>} description={`At T = 1 the entropy is ${fixed(view.value.entropy1, 2)} bits; the maximum for 12 tokens is ${fixed(Math.log2(12), 2)}.`}>
            <Distribution tokens={VOCAB} variant={{ label: "", probabilities: view.value.pT, selected: view.value.ranking[0] ?? 0, note: "" }} />
            <Insight title="What to notice">
              Adding the same number to every logit changes nothing (try the “+1000” preset). Lower temperatures push probability onto the top token; higher ones spread it out. The ranking, and so the greedy choice (▶), never changes with temperature.
            </Insight>
          </Panel>
        </>
      )}
    </div>
  );
}

// ── 2. Greedy versus sampling ───────────────────────────────────────────────────

export function StrategiesExplorer({ state, dispatch }: { state: StrategyState; dispatch: Dispatch<StrategyAction> }) {
  const view = useMemo(() => strategyView(state), [state]);
  return (
    <div className="flex flex-col gap-6">
      <Panel title="1. Prompt and sampling settings" headingId="li-st-config" description="Greedy decoding ignores the temperature, top-p and seed. Sampling uses all three. <pad> and <bos> are never generated.">
        <OptionGroup label="Prompt" options={PROMPT_OPTIONS} value={state.prompt} onChange={(id) => dispatch({ type: "prompt", id })} />
        <OptionGroup label="Temperature" options={TEMP_OPTIONS} value={state.temperature} onChange={(value) => dispatch({ type: "temperature", value })} />
        <OptionGroup label="Top-p" options={TOP_P_OPTIONS} value={state.topP} onChange={(value) => dispatch({ type: "topP", value })} />
        <div className="flex flex-wrap items-center gap-2 text-sm text-muted">
          <span>Seed (0–99,999)</span>
          <NumberField label="Seed" value={state.seed} digits={0} onInput={(raw) => dispatch({ type: "seed", raw })} />
          <button type="button" aria-label="Previous seed" className={BUTTON.secondary} onClick={() => dispatch({ type: "reseed", delta: -1 })}>
            − 1
          </button>
          <button type="button" aria-label="Next seed" className={BUTTON.secondary} onClick={() => dispatch({ type: "reseed", delta: 1 })}>
            + 1
          </button>
        </div>
        <ResetButton onReset={() => dispatch({ type: "reset" })} />
      </Panel>
      {!view.ok ? (
        <ComputeError message={view.message} />
      ) : (
        <Panel title="2. Eight new tokens each way" headingId="li-st-runs" aside={<Badge>Synthetic model</Badge>} description="Prompt tokens are grey, generated tokens blue. Re-running with the same settings always gives the same result.">
          <div className="flex flex-col gap-1">
            <p className="text-xs font-medium text-muted">Greedy (always the argmax)</p>
            <TokenChips tokens={runWords(view.value.greedy)} promptLength={view.value.prompt.length} label="Greedy output" />
          </div>
          <div className="flex flex-col gap-1">
            <p className="text-xs font-medium text-muted">Sampled, seed {state.seed}</p>
            <TokenChips tokens={runWords(view.value.sampled)} promptLength={view.value.prompt.length} label={`Sampled output, seed ${state.seed}`} />
          </div>
          <Scroll label="Draws of the sampled run">
            <table className="w-max border-collapse text-right font-mono text-xs">
              <thead>
                <tr className="text-muted">
                  {["step", "u", "chosen", "its probability", "tokens kept"].map((h) => (
                    <th key={h} scope="col" className="px-2 py-1 font-normal">
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {view.value.sampled.steps.map((s, i) => (
                  <tr key={i} className="border-t border-line">
                    <td className="px-2 py-1">{i + 1}</td>
                    <td className="px-2 py-1 text-sky-300">{fixed(s.choice.u ?? 0, 3)}</td>
                    <td className="px-2 py-1 text-left text-fg">{word(s.choice.token)}</td>
                    <td className="px-2 py-1">{percent(s.choice.final[s.choice.token] ?? 0)}</td>
                    <td className="px-2 py-1 text-muted">{s.choice.kept.filter(Boolean).length}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Scroll>
          <div className="flex flex-col gap-2">
            <p className="text-xs font-medium text-muted">Other seeds, same settings</p>
            {view.value.others.map((o) => (
              <div key={o.seed} className="flex flex-wrap items-center gap-2">
                <span className="w-16 font-mono text-xs text-muted">seed {o.seed}</span>
                <TokenChips tokens={runWords(o.run)} promptLength={view.value.prompt.length} label={`Sampled output, seed ${o.seed}`} />
              </div>
            ))}
          </div>
          <Insight title="What to notice">
            Greedy output never changes. Sampled output depends on the seed, and is reproducible for a given seed. Low temperatures make sampling behave more like greedy; on this small untrained model greedy decoding quickly repeats itself.
          </Insight>
        </Panel>
      )}
    </div>
  );
}

// ── 3. Top-k and top-p ──────────────────────────────────────────────────────────

export function FiltersExplorer({ state, dispatch }: { state: FilterState; dispatch: Dispatch<FilterAction> }) {
  const view = useMemo(() => filterView(state), [state]);
  return (
    <div className="flex flex-col gap-6">
      <Panel title="1. Distribution and filters" headingId="li-f-config" description="Temperature first, then top-k, then top-p, then renormalise: the order Hugging Face uses. p from 0.01 to 1; u from 0 to 0.999.">
        <OptionGroup label="Prompt" options={PROMPT_OPTIONS} value={state.prompt} onChange={(id) => dispatch({ type: "prompt", id })} />
        <OptionGroup label="Temperature" options={TEMP_OPTIONS} value={state.temperature} onChange={(value) => dispatch({ type: "temperature", value })} />
        <OptionGroup label="Top-k" options={[1, 2, 3, 5, 8, 12].map((k) => ({ value: k, label: k === 12 ? "off (k = 12)" : `k = ${k}` }))} value={state.k} onChange={(value) => dispatch({ type: "k", value })} />
        <div className="flex flex-wrap items-center gap-4 text-sm text-muted">
          <label className="flex items-center gap-2">
            Top-p
            <NumberField label="Top-p" value={state.p} onInput={(raw) => dispatch({ type: "p", raw })} />
          </label>
          <label className="flex items-center gap-2">
            Draw with u
            <NumberField label="Uniform number u" value={state.u} digits={3} onInput={(raw) => dispatch({ type: "u", raw })} />
          </label>
        </div>
        <ResetButton onReset={() => dispatch({ type: "reset" })} />
      </Panel>
      {!view.ok ? (
        <ComputeError message={view.message} />
      ) : (
        <>
          <Panel title="2. Before filtering (sorted)" headingId="li-f-before" description={`Σ shows the running total used by top-p; the token that first reaches p = ${state.p} is kept.`}>
            <Distribution tokens={VOCAB} variant={{ label: "", probabilities: view.value.afterK.probabilities, kept: view.value.kept, sorted: true, threshold: state.p, note: "" }} />
          </Panel>
          <Panel title="3. After filtering and renormalising" headingId="li-f-after" aside={<Badge>{`${view.value.kept.filter(Boolean).length} kept`}</Badge>} description={`The kept tokens had ${percent(view.value.keptMass)} of the temperature-adjusted mass; they are rescaled to sum to 100%. With u = ${state.u} the draw is “${word(view.value.token)}”.`}>
            <Distribution tokens={VOCAB} variant={{ label: "", probabilities: view.value.final, kept: view.value.kept, selected: view.value.token, threshold: state.u, note: "" }} />
            <Insight title="What to notice">
              Top-k keeps a fixed number of tokens; top-p keeps however many it takes to reach p, so it keeps fewer when the model is confident (try T = 0.5) and more when it is not (T = 2). The token that crosses p is always kept, so at least one token survives.
            </Insight>
          </Panel>
        </>
      )}
    </div>
  );
}

// ── 4. Repetition penalty ───────────────────────────────────────────────────────

export function PenaltyExplorer({ state, dispatch }: { state: PenaltyState; dispatch: Dispatch<PenaltyAction> }) {
  const view = useMemo(() => penaltyView(state), [state]);
  return (
    <div className="flex flex-col gap-6">
      <Panel title="1. Context and penalty" headingId="li-p-config" description="Tokens marked as seen are penalised once each: positive logits ÷ θ, negative logits × θ. θ = 1 is off.">
        <OptionGroup label="Prompt" options={PROMPT_OPTIONS} value={state.prompt} onChange={(id) => dispatch({ type: "prompt", id })} />
        <div role="group" aria-label="Tokens already in the context" className="flex flex-wrap gap-1.5">
          {VOCAB.map((w, i) => (
            <button key={w} type="button" aria-pressed={state.seen[i] ?? false} onClick={() => dispatch({ type: "toggle", index: i })} className={`rounded-md border px-2 py-1 font-mono text-xs focus-visible:outline-2 focus-visible:outline-accent ${state.seen[i] ? "border-amber-400 bg-amber-400/15 text-amber-200" : "border-line text-muted hover:text-fg"}`}>
              {w}
            </button>
          ))}
        </div>
        <OptionGroup label="Penalty θ" options={PENALTIES.map((p) => ({ value: p as number, label: `θ = ${p}` }))} value={state.penalty} onChange={(value) => dispatch({ type: "penalty", value })} />
        <ResetButton onReset={() => dispatch({ type: "reset" })} />
      </Panel>
      {!view.ok ? (
        <ComputeError message={view.message} />
      ) : (
        <Panel title="2. Logits and probabilities, before and after" headingId="li-p-table" description="Probabilities exclude <pad> and <bos> (suppressed) and are renormalised.">
          <Scroll label="Repetition penalty table">
            <table className="w-max border-collapse text-right font-mono text-xs">
              <thead>
                <tr className="text-muted">
                  {["token", "seen", "logit", "penalised", "p before", "p after"].map((h) => (
                    <th key={h} scope="col" className="px-2 py-1 font-normal">
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {VOCAB.map((w, i) => (
                  <tr key={w} className={`border-t border-line ${state.seen[i] ? "bg-amber-400/10" : ""}`}>
                    <th scope="row" className="px-2 py-1 text-left font-normal text-fg">
                      {w}
                    </th>
                    <td className="px-2 py-1">{state.seen[i] ? "yes" : ""}</td>
                    <td className="px-2 py-1">{fixed(view.value.logits[i] ?? 0, 2)}</td>
                    <td className="px-2 py-1 text-amber-300">{fixed(view.value.penalised[i] ?? 0, 2)}</td>
                    <td className="px-2 py-1">{percent(view.value.before[i] ?? 0)}</td>
                    <td className="px-2 py-1 text-emerald-300">{percent(view.value.after[i] ?? 0)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Scroll>
          <div className="flex flex-col gap-1">
            <p className="text-xs font-medium text-muted">Greedy, no penalty</p>
            <TokenChips tokens={runWords(view.value.without)} promptLength={view.value.without.prompt.length} label="Greedy output without a penalty" />
          </div>
          <div className="flex flex-col gap-1">
            <p className="text-xs font-medium text-muted">Greedy, θ = {state.penalty} (the run penalises its own prompt and output)</p>
            <TokenChips tokens={runWords(view.value.with)} promptLength={view.value.with.prompt.length} label="Greedy output with the penalty" />
          </div>
          <Insight title="What to notice">
            A negative logit gets MORE negative (×θ), never less: dividing it would make a seen token more likely. The penalty is per token, not per occurrence. Too large a penalty also blocks words that legitimately repeat, such as “the”.
          </Insight>
        </Panel>
      )}
    </div>
  );
}

// ── 5. The generation loop ──────────────────────────────────────────────────────

export function LoopExplorer({ state, dispatch }: { state: LoopState; dispatch: Dispatch<LoopAction> }) {
  const view = useMemo(() => loopView(state), [state]);
  return (
    <div className="flex flex-col gap-6">
      <Panel title="1. Generation settings" headingId="li-l-config" description="Max new tokens from 1 to 16; the context limit is 32 tokens.">
        <OptionGroup label="Prompt" options={PROMPT_OPTIONS} value={state.prompt} onChange={(id) => dispatch({ type: "prompt", id })} />
        <OptionGroup label="Strategy" options={[{ value: "greedy" as const, label: "Greedy" }, { value: "sample" as const, label: "Sample" }]} value={state.strategy} onChange={(value) => dispatch({ type: "strategy", value })} />
        {state.strategy === "sample" && (
          <>
            <OptionGroup label="Temperature" options={TEMP_OPTIONS} value={state.temperature} onChange={(value) => dispatch({ type: "temperature", value })} />
            <OptionGroup label="Top-p" options={TOP_P_OPTIONS} value={state.topP} onChange={(value) => dispatch({ type: "topP", value })} />
          </>
        )}
        <div className="flex flex-wrap items-center gap-4 text-sm text-muted">
          {state.strategy === "sample" && (
            <label className="flex items-center gap-2">
              Seed
              <NumberField label="Seed" value={state.seed} digits={0} onInput={(raw) => dispatch({ type: "seed", raw })} />
            </label>
          )}
          <label className="flex items-center gap-2">
            Max new tokens
            <NumberField label="Max new tokens" value={state.maxNewTokens} digits={0} onInput={(raw) => dispatch({ type: "max", raw })} />
          </label>
          <label className="flex items-center gap-2">
            <input type="checkbox" checked={state.eos} onChange={(e) => dispatch({ type: "eos", value: e.target.checked })} className="h-4 w-4 accent-blue-500" />
            Stop at &lt;eos&gt;
          </label>
        </div>
        <ResetButton onReset={() => dispatch({ type: "reset" })} />
      </Panel>
      {!view.ok ? (
        <ComputeError message={view.message} />
      ) : (
        <Panel
          title="2. Step through the loop"
          headingId="li-l-steps"
          aside={<Badge>{`stopped: ${view.value.run.stopReason}`}</Badge>}
          description={`${view.value.run.generated.length} token(s) generated. Each step reads the whole sequence so far and chooses one token.`}
        >
          <div className="flex flex-wrap items-center gap-2">
            <button type="button" className={BUTTON.secondary} disabled={view.value.step === 0} onClick={() => dispatch({ type: "step", value: view.value.step - 1 })}>
              ‹ Back
            </button>
            <button type="button" className={BUTTON.secondary} disabled={view.value.step >= view.value.run.steps.length - 1} onClick={() => dispatch({ type: "step", value: view.value.step + 1 })}>
              Next ›
            </button>
            <span className="font-mono text-xs text-muted" aria-live="polite">
              step {view.value.step + 1} / {view.value.run.steps.length}
            </span>
          </div>
          <TokenChips tokens={view.value.words.slice(0, (view.value.current?.position ?? 0) + 1)} promptLength={view.value.run.prompt.length} current={view.value.current?.position ?? 0} label="Sequence after this step" />
          {view.value.current && (
            <>
              <StatList
                label="This step"
                stats={[
                  { label: "position", value: String(view.value.current.position) },
                  { label: "context", value: `${view.value.current.context.length} tokens` },
                  { label: "u", value: view.value.current.choice.u === null ? "— (greedy)" : fixed(view.value.current.choice.u, 3) },
                  { label: "chosen", value: word(view.value.current.choice.token) },
                ]}
              />
              <Distribution tokens={VOCAB} variant={{ label: "", probabilities: view.value.current.choice.scaled === null ? view.value.current.choice.probabilities : view.value.current.choice.final, kept: view.value.current.choice.kept, selected: view.value.current.choice.token, note: "" }} />
            </>
          )}
          <Insight title="What to notice">
            Every generated token becomes input for the next step. The run ends at the first of: &lt;eos&gt; chosen (if enabled), the token budget, or the 32-token context. Greedy steps use no random number.
          </Insight>
        </Panel>
      )}
    </div>
  );
}

// ── 6. KV cache ─────────────────────────────────────────────────────────────────

export function CacheExplorer({ state, dispatch }: { state: CacheState; dispatch: Dispatch<CacheAction> }) {
  const view = useMemo(() => cacheView(state), [state]);
  const current = view.ok ? view.value.steps[state.step] : undefined;
  return (
    <div className="flex flex-col gap-6">
      <Panel title="1. Prompt and steps" headingId="li-c-config" description="Greedy decoding with a repetition penalty of 5. New tokens from 1 to 12.">
        <OptionGroup label="Prompt" options={PROMPT_OPTIONS} value={state.prompt} onChange={(id) => dispatch({ type: "prompt", id })} />
        <div className="flex flex-wrap items-center gap-4 text-sm text-muted">
          <label className="flex items-center gap-2">
            New tokens
            <NumberField label="New tokens" value={state.newTokens} digits={0} onInput={(raw) => dispatch({ type: "newTokens", raw })} />
          </label>
        </div>
        <OptionGroup label="Layer" options={[{ value: 0, label: "Layer 1" }, { value: 1, label: "Layer 2" }]} value={state.layer} onChange={(value) => dispatch({ type: "layer", value })} />
        <ResetButton onReset={() => dispatch({ type: "reset" })} />
      </Panel>
      {!view.ok ? (
        <ComputeError message={view.message} />
      ) : view.value.steps.length === 0 || !current ? (
        <Panel title="2. Prefill only" headingId="li-c-prefill" description="With one new token the first token comes from the prefill; generate at least two to see a cached decoding step.">
          <TokenChips tokens={view.value.sequence} promptLength={view.value.prompt.length} label="Sequence" />
        </Panel>
      ) : (
        <Panel title="2. One cached decoding step" headingId="li-c-step" aside={<Badge>{current.maxDifference === 0 ? "cached = uncached, exactly" : `max |cached − uncached| = ${current.maxDifference.toExponential(1)}`}</Badge>} description="The prompt's keys came from the prefill. Each decoding step appends ONE key row and attends the new query to every cached row.">
          <div className="flex flex-wrap items-center gap-2">
            <button type="button" className={BUTTON.secondary} disabled={state.step === 0} onClick={() => dispatch({ type: "step", value: state.step - 1 })}>
              ‹ Back
            </button>
            <button type="button" className={BUTTON.secondary} disabled={state.step >= view.value.steps.length - 1} onClick={() => dispatch({ type: "step", value: state.step + 1 })}>
              Next ›
            </button>
            <span className="font-mono text-xs text-muted" aria-live="polite">
              decode step {state.step + 1} / {view.value.steps.length}: “{word(current.token)}” at position {current.position}
            </span>
          </div>
          <TokenChips tokens={view.value.sequence.slice(0, current.position + 1)} promptLength={view.value.prompt.length} current={current.position} label="Sequence so far" />
          <div className="grid gap-4 lg:grid-cols-2">
            <div className="flex min-w-0 flex-col gap-1">
              <p className="text-xs text-muted">Cached keys K, layer {state.layer + 1} — the last row was just appended</p>
              <Scroll label="Cached keys">
                <GroupedTensor tensor={tensor(`K [${current.keys.length} × 8]`, current.keys, view.value.sequence.slice(0, current.cacheLength), Array.from({ length: 8 }, (_, i) => `d${i}`))} groupWidth={4} highlightRow={current.cacheLength - 1} />
              </Scroll>
            </div>
            <div className="flex min-w-0 flex-col gap-1">
              <p className="text-xs text-muted">Attention of the new query, head 1: [1 × {current.cacheLength}]</p>
              <Scroll label="New query attention weights">
                <GroupedTensor tensor={tensor("weights", current.weights, [word(current.token)], view.value.sequence.slice(0, current.cacheLength))} />
              </Scroll>
            </div>
          </div>
          <StatList
            label="Cost of this step"
            stats={[
              { label: "positions in the cache", value: String(current.cacheLength) },
              { label: "multiplications, cached", value: big(current.cachedMultiplications) },
              { label: "multiplications, no cache", value: big(current.uncachedMultiplications) },
              { label: "cached / uncached", value: `${((100 * current.cachedMultiplications) / current.uncachedMultiplications).toFixed(0)}%` },
            ]}
          />
          <Insight title="What to notice">
            The cache grows by exactly one row per step and the new query&rsquo;s weights get one column wider: attention still covers the whole context. The cached logits equal a full recompute up to rounding (the badge shows the largest difference).
          </Insight>
        </Panel>
      )}
    </div>
  );
}

// ── 7. Cost, memory and latency ─────────────────────────────────────────────────

const TIMING_FIELDS: readonly { field: keyof TimelineModel; label: string }[] = [
  { field: "prefillMsPerToken", label: "Prefill ms per prompt token" },
  { field: "decodeMsPerStep", label: "Decode ms per step" },
  { field: "decodeMsPerContextToken", label: "Extra ms per context token" },
];

export function PerformanceExplorer({ state, dispatch }: { state: PerformanceState; dispatch: Dispatch<PerformanceAction> }) {
  const view = useMemo(() => performanceView(state), [state]);
  return (
    <div className="flex flex-col gap-6">
      <Panel title="1. Model, request and timing" headingId="li-perf-config" description="Prompt up to 131,072 tokens, up to 4,096 new tokens, batch up to 256. Timings are an illustrative model (0–1000 ms), not a benchmark.">
        <PresetPicker presets={MODEL_PRESETS} current={state.model} onSelect={(id) => dispatch({ type: "model", id: id as PerformanceState["model"] })} />
        <div className="flex flex-wrap items-center gap-4 text-sm text-muted">
          {(["promptLength", "newTokens", "batch"] as const).map((field) => (
            <label key={field} className="flex items-center gap-2">
              {field === "promptLength" ? "Prompt tokens" : field === "newTokens" ? "New tokens" : "Batch"}
              <NumberField label={field === "promptLength" ? "Prompt tokens" : field === "newTokens" ? "New tokens" : "Batch"} value={state[field]} digits={0} onInput={(raw) => dispatch({ type: "field", field, raw })} />
            </label>
          ))}
        </div>
        <OptionGroup label="KV-cache precision" options={PRECISIONS.map((p) => ({ value: p.value as number, label: p.label }))} value={state.bytesPerValue} onChange={(value) => dispatch({ type: "precision", value })} />
        <div className="flex flex-wrap items-center gap-4 text-sm text-muted">
          {TIMING_FIELDS.map(({ field, label }) => (
            <label key={field} className="flex items-center gap-2">
              {label}
              <NumberField label={label} value={state.timing[field]} digits={3} onInput={(raw) => dispatch({ type: "timing", field, raw })} />
            </label>
          ))}
        </div>
        <ResetButton onReset={() => dispatch({ type: "reset" })} />
      </Panel>
      {!view.ok ? (
        <ComputeError message={view.message} />
      ) : (
        <>
          <Panel title="2. KV-cache memory" headingId="li-perf-memory" description={`2 × ${view.value.model.layers} layers × ${view.value.model.kvHeads} KV heads × ${view.value.model.headDim} × ${(state.promptLength + state.newTokens).toLocaleString("en-US")} tokens × ${state.batch} × ${state.bytesPerValue} B.`}>
            <StatList
              label="Memory"
              stats={[
                { label: "per token", value: bytes(view.value.perToken) },
                { label: "whole cache", value: bytes(view.value.cacheBytes) },
                { label: "per sequence", value: bytes(view.value.cacheBytes / state.batch) },
                { label: "KV heads", value: String(view.value.model.kvHeads) },
              ]}
            />
          </Panel>
          <Panel title="3. Multiplications" headingId="li-perf-compute" description={`Large matrix products only (norms and softmax left out).${view.value.totalsCapped ? " Totals cover the first 1,024 new tokens." : ""}`}>
            <StatList
              label="Compute"
              stats={[
                { label: "with a KV cache", value: `≈ ${big(view.value.totals.cached)}` },
                { label: "without a cache", value: `≈ ${big(view.value.totals.uncached)}` },
                { label: "saving", value: `${view.value.totals.speedup.toFixed(1)}×` },
                { label: "first → last cached step", value: `${big(view.value.firstStep)} → ${big(view.value.lastStep)}` },
              ]}
            />
          </Panel>
          <Panel title="4. Latency (illustrative timing model)" headingId="li-perf-latency" description="TTFT = prefill + first step. TPOT = the average gap afterwards. Throughput = output tokens ÷ total time, for this one request.">
            <StatList
              label="Latency"
              stats={[
                { label: "time to first token", value: `${view.value.metrics.ttftMs.toFixed(1)} ms` },
                { label: "time per output token", value: view.value.metrics.tpotMs === null ? "—" : `${view.value.metrics.tpotMs.toFixed(2)} ms` },
                { label: "total", value: `${(view.value.metrics.totalMs / 1000).toFixed(2)} s` },
                { label: "throughput", value: `${view.value.metrics.tokensPerSecond.toFixed(1)} tok/s` },
              ]}
            />
            <TimelineBars times={view.value.times} />
            <Insight title="What to notice">
              A longer prompt raises TTFT (prefill) and, slightly, every later step (attention over a longer cache). Grouped-query attention (LLaMA 2 70B) shrinks the cache per token; lower precision halves it again. These are estimates for reasoning, not measurements of any system.
            </Insight>
          </Panel>
        </>
      )}
      <LlmFigureSwitch figure={FIG_LATENCY} />
    </div>
  );
}

/** Arrival time of (a sample of) the output tokens, as horizontal bars. */
function TimelineBars({ times }: { times: readonly number[] }) {
  const picks = [...new Array(Math.min(8, times.length)).keys()].map((i) => Math.round((i * (times.length - 1)) / Math.max(1, Math.min(8, times.length) - 1)));
  const last = times[times.length - 1] ?? 1;
  return (
    <ul className="flex flex-col gap-1" aria-label="Token arrival times">
      {picks.map((i) => (
        <li key={i} className="grid grid-cols-[5.5rem_1fr_5.5rem] items-center gap-2 font-mono text-xs">
          <span className="text-muted">token {i + 1}</span>
          <span className="h-3 rounded bg-canvas" aria-hidden="true">
            <span className="block h-3 rounded" style={{ width: `${((times[i] ?? 0) / last) * 100}%`, backgroundColor: i === 0 ? TONES.cache.hex : TONES.output.hex }} />
          </span>
          <span className="text-right text-fg">{(times[i] ?? 0).toFixed(0)} ms</span>
        </li>
      ))}
    </ul>
  );
}

