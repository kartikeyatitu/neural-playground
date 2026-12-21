/**
 * Every figure of the LLM Inference lesson, computed by lib/inference on the synthetic decoder-only
 * model of Module 07 (./example-data.ts). Costs use GPT-2 small's and LLaMA 2's published sizes;
 * timelines use an ILLUSTRATIVE cost model, labelled as such.
 */
import { decoderOnlyForward } from "../../lib/architectures/architectures";
import { illustrativeTimeline, kvCacheBytes, stepMultiplications, type TimelineModel } from "../../lib/inference/cost";
import { generate, type GenerationResult } from "../../lib/inference/generate";
import { decodeStep, prefill } from "../../lib/inference/kv-cache";
import { allowedProbabilities, applyRepetitionPenalty, applyTemperature, greedyToken, logitsToProbabilities, rankTokens, sampleIndex, topKFilter, topPFilter } from "../../lib/inference/sampling";
import type { DiagramColumn, DistributionVariant, FigureVector, GenerationStep, LlmFigure } from "../llm/figure-types";
import { EOS, GPT2_COST, MODEL, NEXT_LOGITS, PROMPT, PROMPT_WORDS, SUPPRESS, VOCAB, decoding, ids, words } from "./example-data";

const pct = (p: number) => `${(100 * p).toFixed(1)}%`;
const r2 = (v: number) => Math.round(v * 100) / 100;
const ALLOWED = VOCAB.map((_, i) => !SUPPRESS.includes(i));
const RUN = decoderOnlyForward(PROMPT, MODEL);

// ── Logits and softmax ─────────────────────────────────────────────────────────

export const P_ALL = logitsToProbabilities(NEXT_LOGITS);
/** The distribution actually sampled from at T = 1: special tokens removed, renormalised. */
export const P = allowedProbabilities(NEXT_LOGITS, ALLOWED);
export const RANKED = rankTokens(P);
const name = (i: number) => VOCAB[i] ?? "?";

export const FIG_LOGITS: LlmFigure = {
  kind: "stages",
  caption: "From the last hidden state to one logit per vocabulary word",
  note: "A real forward pass of the synthetic Module 07 model on “<bos> the cat”. Weights are seeded, not trained, so the scores carry no meaning; how a token is chosen from them is what this module studies.",
  stages: [
    { label: "Last hidden state", note: "After the final norm: the model's summary of “<bos> the cat” at the last position, [1 × d_model].", tensors: [{ tensor: { name: "h", values: [RUN.output[2] ?? []], rowLabels: ["cat₂"], columnLabels: Array.from({ length: 8 }, (_, i) => `d${i}`), digits: 2 }, tone: "output" }] },
    { label: "Logits h · Eᵀ", note: "One unbounded score per vocabulary word, [1 × V]. Higher means more likely; only differences between logits matter.", tensors: [{ tensor: { name: "logits", values: [NEXT_LOGITS], rowLabels: ["next"], columnLabels: VOCAB, digits: 2 }, tone: "logits" }] },
  ],
};

const max = Math.max(...NEXT_LOGITS);
const vec = (label: string, values: readonly number[], tone: FigureVector["tone"], note?: string): FigureVector => ({ name: label, values: values.map(r2), tone, ...(note ? { note } : {}) });
export const FIG_SOFTMAX: LlmFigure = {
  kind: "vectors",
  caption: "Stable softmax, step by step",
  features: VOCAB,
  variants: [
    {
      label: "Logits",
      note: `Subtract the largest logit (${r2(max)}), exponentiate, divide by the sum. Every exponent is ≤ 0, so nothing overflows; the largest term is exactly 1.`,
      vectors: [vec("z", NEXT_LOGITS, "logits"), vec("z − max z", NEXT_LOGITS.map((z) => z - max), "muted"), vec("exp(z − max z)", NEXT_LOGITS.map((z) => Math.exp(z - max)), "attention"), vec("p = softmax(z)", P_ALL, "output", "sums to 1")],
    },
    {
      label: "Logits + 1000",
      note: "Adding the same constant to every logit changes nothing: z − max z is identical. A naive exp(1000) would overflow to ∞.",
      vectors: [vec("z + 1000", NEXT_LOGITS.map((z) => z + 1000), "logits"), vec("z − max z", NEXT_LOGITS.map((z) => z - max), "muted"), vec("p", logitsToProbabilities(NEXT_LOGITS.map((z) => z + 1000)), "output", "identical")],
    },
  ],
};

export const FIG_SUPPRESS: LlmFigure = {
  kind: "distribution",
  caption: "The model's next-token distribution, and the same with special tokens suppressed",
  tokens: VOCAB,
  variants: [
    { label: "All tokens", probabilities: P_ALL, selected: greedyToken(NEXT_LOGITS), note: `This untrained model puts ${pct(P_ALL[1] ?? 0)} on <bos>. Generation here suppresses <bos> and <pad>; which tokens to suppress depends on the model and task.` },
    { label: "<pad>, <bos> suppressed", probabilities: P, kept: ALLOWED, selected: greedyToken(NEXT_LOGITS, ALLOWED), note: `The remaining probabilities are renormalised to sum to 1: “${name(RANKED[0] ?? 0)}” ${pct(P[RANKED[0] ?? 0] ?? 0)}, “${name(RANKED[1] ?? 0)}” ${pct(P[RANKED[1] ?? 0] ?? 0)}, “${name(RANKED[2] ?? 0)}” ${pct(P[RANKED[2] ?? 0] ?? 0)}.` },
  ],
};

// ── Generation runs ───────────────────────────────────────────────────────────

const top3 = (probabilities: readonly number[]) =>
  rankTokens(probabilities)
    .slice(0, 3)
    .map((i) => ({ token: name(i), probability: probabilities[i] ?? 0 }));

function runFigure(run: GenerationResult, note: (token: string, i: number) => string, withCache = false): GenerationStep[] {
  const prompt = words(run.prompt);
  const steps: GenerationStep[] = [{ tokens: prompt, newIndex: -1, note: "The prompt.", ...(withCache ? { cache: { stored: 0, computed: prompt.length } } : {}) }];
  run.steps.forEach((s, i) => {
    const tokens = [...prompt, ...words(run.generated.slice(0, i + 1))];
    const shown = s.choice.scaled === null ? allowedProbabilities(s.choice.penalised, s.choice.kept) : s.choice.final;
    steps.push({ tokens, newIndex: tokens.length - 1, note: note(name(s.choice.token), i), candidates: top3(shown), ...(withCache ? { cache: { stored: s.position, computed: 1 } } : {}) });
  });
  return steps;
}

export const GREEDY_RUN = generate(PROMPT, MODEL, { decoding: decoding({ kind: "greedy" }), maxNewTokens: 8, seed: 0, cache: true, eosToken: EOS });
export const FIG_GREEDY_LOOP: LlmFigure = {
  kind: "generation",
  caption: "Greedy decoding: always the most probable token",
  note: "Deterministic: the same prompt always gives the same output. This small, synthetic, untrained model falls into a loop. That illustrates a behaviour greedy decoding can produce; it is not evidence about trained models.",
  steps: runFigure(GREEDY_RUN, (t, i) => `Step ${i + 1}: the argmax is “${t}”. Nothing random happens.`),
};

export const PENALTY_RUN = generate(PROMPT, MODEL, { decoding: decoding({ kind: "greedy" }, 5), maxNewTokens: 8, seed: 0, cache: true, eosToken: EOS });
export const FIG_PENALTY_GEN: LlmFigure = {
  kind: "generation",
  caption: "Greedy decoding with a repetition penalty of 5",
  note: "Every token already in the context has its logit divided (if positive) or multiplied (if negative) by 5, so the loop is broken, though the model soon settles on another word.",
  steps: runFigure(PENALTY_RUN, (t, i) => `Step ${i + 1}: “${t}”, after penalising every earlier token.`),
};

export const SAMPLED_RUN = generate(PROMPT, MODEL, { decoding: decoding({ kind: "sample", temperature: 1.5 }), maxNewTokens: 8, seed: 3, cache: true, eosToken: EOS });
export const FIG_SAMPLED_RUN: LlmFigure = {
  kind: "generation",
  caption: "Sampling at T = 1.5 with seed 3: the autoregressive loop",
  note: "Each step runs the model on the sequence so far, turns the last logits into a distribution, draws one token, and appends it. The same seed always gives the same draws.",
  steps: runFigure(SAMPLED_RUN, (t, i) => `Step ${i + 1}: drew “${t}” with u = ${(SAMPLED_RUN.steps[i]?.choice.u ?? 0).toFixed(3)}.`),
};

export const EOS_RUN = generate(PROMPT, MODEL, { decoding: decoding({ kind: "sample", temperature: 2 }), maxNewTokens: 8, seed: 3, cache: true, eosToken: EOS });
export const FIG_EOS_RUN: LlmFigure = {
  kind: "generation",
  caption: "Stopping: the end-of-sequence token",
  note: `Generation stops as soon as <eos> is chosen (here after ${EOS_RUN.generated.length} tokens), or after the token budget, or when the context window is full, whichever comes first.`,
  steps: runFigure(EOS_RUN, (t, i) => (t === "<eos>" ? `Step ${i + 1}: <eos> was drawn, so generation stops (stop reason: ${EOS_RUN.stopReason}).` : `Step ${i + 1}: “${t}”; not <eos>, so the loop continues.`)),
};

export const SEED_ROWS = [1, 2, 3, 4].map((seed) => {
  const run = generate(PROMPT, MODEL, { decoding: decoding({ kind: "sample", temperature: 1.2, topP: 0.9 }), maxNewTokens: 8, seed, cache: true, eosToken: EOS });
  return [String(seed), words(run.generated).join(" "), run.stopReason];
});

// ── Temperature ───────────────────────────────────────────────────────────────

const tempered = (t: number) => allowedProbabilities(applyTemperature(NEXT_LOGITS, t), ALLOWED);
const entropy = (p: readonly number[]) => -p.reduce((s, v) => s + (v > 0 ? v * Math.log2(v) : 0), 0);
export const FIG_TEMPERATURE: LlmFigure = {
  kind: "distribution",
  caption: "Temperature reshapes the distribution without changing the ranking",
  tokens: VOCAB,
  variants: [0.5, 1, 2].map((t): DistributionVariant => {
    const p = tempered(t);
    return { label: `T = ${t}`, probabilities: p, kept: ALLOWED, note: `softmax(z / ${t}): the top token gets ${pct(p[RANKED[0] ?? 0] ?? 0)}; entropy ${entropy(p).toFixed(2)} bits. ${t < 1 ? "Below 1: sharper, closer to greedy." : t > 1 ? "Above 1: flatter, more surprising choices." : "T = 1: the model's own distribution."}` };
  }),
};

const TS = Array.from({ length: 12 }, (_, i) => 0.25 * (i + 1));
export const FIG_TEMPERATURE_CURVE: LlmFigure = {
  kind: "curves",
  caption: "Probability of the three most likely tokens as the temperature changes",
  note: "As T → 0 the top token's probability approaches 1 here, because one logit is strictly largest (with tied largest logits they would share it); as T grows every allowed token approaches 1/10. T = 0 itself is not allowed: use greedy decoding.",
  xs: TS,
  curves: RANKED.slice(0, 3).map((i, k) => ({ label: `“${name(i)}”`, tone: (["output", "attention", "ffn"] as const)[k] ?? "muted", ys: TS.map((t) => tempered(t)[i] ?? 0) })),
  probes: [0.5, 1, 2, 3].map((x) => ({ x, values: RANKED.slice(0, 3).map((i) => tempered(x)[i] ?? 0) })),
};

// ── Top-k and top-p ───────────────────────────────────────────────────────────

export const FIG_TOP_K: LlmFigure = {
  kind: "distribution",
  caption: "Top-k: keep the k most probable tokens, then renormalise",
  tokens: VOCAB,
  variants: [1, 3, 5].map((k): DistributionVariant => {
    const r = topKFilter(P, k);
    const mass = P.reduce((s, p, i) => s + (r.kept[i] ? p : 0), 0);
    return { label: `k = ${k}`, probabilities: r.probabilities, kept: r.kept, sorted: true, note: `The ${k} kept token${k > 1 ? "s" : ""} had ${pct(mass)} of the mass; after renormalising they sum to 100%.${k === 1 ? " k = 1 is greedy decoding." : ""}` };
  }),
};

export const FIG_TOP_P: LlmFigure = {
  kind: "distribution",
  caption: "Top-p (nucleus): keep tokens until their mass reaches p, including the one that crosses it",
  tokens: VOCAB,
  variants: [0.5, 0.75, 0.9].map((p): DistributionVariant => {
    const r = topPFilter(P, p);
    const n = r.kept.filter(Boolean).length;
    return { label: `p = ${p}`, probabilities: P, kept: r.kept, sorted: true, threshold: p, note: `Walk down the sorted list adding probabilities: ${n} token${n > 1 ? "s" : ""} reach ${pct(r.mass)} ≥ ${p}. The last one crosses p and is kept. Their probabilities are then divided by ${r.mass.toFixed(3)}.` };
  }),
};

export const FIG_TOP_P_ADAPTS: LlmFigure = {
  kind: "distribution",
  caption: "The same p = 0.9 keeps few tokens when the model is confident and many when it is not",
  tokens: VOCAB,
  variants: [0.5, 2].map((t): DistributionVariant => {
    const p = tempered(t);
    const r = topPFilter(p, 0.9);
    return { label: t < 1 ? "Peaked (T = 0.5)" : "Flat (T = 2)", probabilities: p, kept: r.kept, sorted: true, threshold: 0.9, note: `${r.kept.filter(Boolean).length} tokens kept. Top-k would keep the same number whatever the shape; top-p adapts.` };
  }),
};

// ── Sampling ──────────────────────────────────────────────────────────────────

export const FIG_SAMPLING_CDF: LlmFigure = {
  kind: "distribution",
  caption: "Inverse-CDF sampling: the first token whose running total exceeds u",
  note: "u comes from a seeded generator (mulberry32), so a run can be repeated exactly. Zero-probability tokens are never drawn.",
  tokens: VOCAB,
  variants: [0.1, 0.45, 0.8].map((u): DistributionVariant => ({ label: `u = ${u}`, probabilities: P, kept: ALLOWED, threshold: u, selected: sampleIndex(P, u), note: `Add probabilities in vocabulary order; the total first exceeds ${u} at “${name(sampleIndex(P, u))}”.` })),
};

// ── Repetition penalty ────────────────────────────────────────────────────────

export const PENALTY_HISTORY = ids([...PROMPT_WORDS, "ran"]);
export const PENALISED = applyRepetitionPenalty(NEXT_LOGITS, PENALTY_HISTORY, 2);
export const FIG_PENALTY: LlmFigure = {
  kind: "vectors",
  caption: "A repetition penalty of 2 for the tokens already in “<bos> the cat ran”",
  features: VOCAB,
  variants: [
    {
      label: "Penalty 2",
      note: "Positive logits of seen tokens are divided by 2, negative ones multiplied by 2: both move down. Unseen tokens are unchanged.",
      vectors: [vec("logits", NEXT_LOGITS, "logits"), vec("penalised", PENALISED, "residual", "seen: <bos>, the, cat, ran")],
    },
  ],
};

// ── The loop and the cache ────────────────────────────────────────────────────

const loopColumn: DiagramColumn = {
  title: "One generation step",
  repeat: "until a stop",
  nodes: [
    { kind: "io", label: "tokens so far", shape: "[t]" },
    { kind: "op", label: "Decoder-only model", detail: "Module 07", tone: "attention" },
    { kind: "io", label: "logits of the last position", shape: "[V]" },
    { kind: "op", label: "Repetition penalty, suppress special tokens", tone: "norm" },
    { kind: "op", label: "Greedy, or ÷T → softmax → top-k → top-p → sample", tone: "logits" },
    { kind: "io", label: "next token", shape: "1 id" },
    { kind: "op", label: "Append; stop at <eos>, the token budget or the context limit", tone: "output" },
  ],
};
export const FIG_LOOP_DIAGRAM: LlmFigure = { kind: "diagram", caption: "The autoregressive loop", variants: [{ label: "Loop", note: "Every new token goes back in as input. One token per step: generation is inherently sequential.", columns: [loopColumn] }] };

export const CACHE_RUN = generate(PROMPT, MODEL, { decoding: decoding({ kind: "greedy" }, 5), maxNewTokens: 6, seed: 0, cache: true, eosToken: EOS });
export const FIG_CACHE_RUN: LlmFigure = {
  kind: "generation",
  caption: "With a KV cache, each step computes keys and values for ONE new position",
  note: "Orange: keys and values reused from the cache. Green: computed at this step. The prompt is processed once (prefill); afterwards one position per step.",
  steps: runFigure(CACHE_RUN, (t, i) => `Step ${i + 1}: “${t}”. The new position's K and V are appended; its query still attends to all ${(CACHE_RUN.steps[i]?.position ?? 0) + 1} positions.`, true),
};

const prefillColumn: DiagramColumn = {
  title: "Prefill (once per request)",
  nodes: [
    { kind: "io", label: "the whole prompt", shape: "[n × d]" },
    { kind: "op", label: "Causal forward pass, all positions in parallel", tone: "attention" },
    { kind: "input", label: "K, V of every layer → cache", tone: "cache" },
    { kind: "io", label: "logits of the last position → token 1", shape: "[V]" },
  ],
};
const decodeColumn: DiagramColumn = {
  title: "Decode (once per new token)",
  repeat: "× tokens",
  nodes: [
    { kind: "io", label: "the newest token only", shape: "[1 × d]" },
    { kind: "op", label: "q, k, v for this position", tone: "attention" },
    { kind: "input", label: "append k, v; read all cached K, V", tone: "cache" },
    { kind: "op", label: "q attends to every cached position", detail: "[1 × t] weights", tone: "attention" },
    { kind: "io", label: "logits → next token", shape: "[V]" },
  ],
};
export const FIG_PREFILL_DECODE: LlmFigure = { kind: "diagram", caption: "Prefill and decode", variants: [{ label: "Two phases", note: "Prefill is one big parallel pass (it decides time to first token). Decode is many small sequential steps (they decide time per output token).", columns: [prefillColumn, decodeColumn] }] };

const SEQ = [...PROMPT, ...CACHE_RUN.generated];
const SEQ_WORDS = words(SEQ);
const T = 6;
export const FIG_CACHED_ATTENTION: LlmFigure = {
  kind: "masks",
  caption: `The attention computed when token ${T} is processed, without and with a cache`,
  note: "The cache avoids recomputing the earlier positions' representations and their key and value projections. It does not remove attention over the context: the new query still scores all t keys and reads all t values, so each step's attention cost grows with t.",
  grids: [
    { label: "No cache: recompute everything", rows: SEQ_WORDS.slice(0, T), columns: SEQ_WORDS.slice(0, T), allowed: SEQ_WORDS.slice(0, T).map((_, i) => SEQ_WORDS.slice(0, T).map((__, j) => j <= i)), tone: "muted", note: `${(T * (T + 1)) / 2} scores, and Q, K, V, FFN for all ${T} positions.` },
    { label: "KV cache: one new query", rows: [`${SEQ_WORDS[T - 1] ?? ""} (new)`], columns: SEQ_WORDS.slice(0, T), allowed: [SEQ_WORDS.slice(0, T).map(() => true)], tone: "cache", note: `${T} scores; Q, K, V and the FFN for one position.` },
  ],
};

let cached = prefill(PROMPT, MODEL).cache;
const DECODED = CACHE_RUN.generated.slice(0, 3).map((id) => {
  const step = decodeStep(id, cached, MODEL);
  cached = step.cache;
  return step;
});
export const FIG_CACHE_WEIGHTS: LlmFigure = {
  kind: "stages",
  caption: "Cached decoding steps: the new query's attention (layer 1, head 1) widens by one key each step",
  note: "Computed by decodeStep against the KV cache; the tests check these logits equal the full forward pass within 10⁻¹⁰.",
  stages: DECODED.map((step, i) => {
    const t = PROMPT.length + i + 1;
    return { label: `t = ${t}`, note: `The new token “${SEQ_WORDS[t - 1] ?? ""}” attends to all ${t} cached positions.`, tensors: [{ tensor: { name: "weights", values: step.layers[0]?.heads[0]?.weights ?? [], rowLabels: [`${SEQ_WORDS[t - 1] ?? ""}`], columnLabels: SEQ_WORDS.slice(0, t), digits: 2 }, tone: "cache" }] };
  }),
};

// ── Cost, memory and latency ──────────────────────────────────────────────────

const M = 1e6;
const fixedPart = GPT2_COST.layers * (4 * GPT2_COST.dModel ** 2 + 2 * GPT2_COST.dModel * GPT2_COST.dFf);
export const FIG_STEP_COST: LlmFigure = {
  kind: "bars",
  caption: "Multiplications for ONE cached decoding step of GPT-2 small, by context length",
  note: "Illustrative counts of the large matrix products, not a benchmark. Projections, FFN and the head cost the same at every step; attention over the cache grows linearly with the context. Without a cache, the projections and FFN would also be repeated for every earlier position.",
  unit: "million multiplications",
  groups: [512, 2048, 8192].map((t) => ({
    label: `t = ${t.toLocaleString("en-US")}`,
    parts: [
      { label: "Q, K, V, O and FFN", value: r2(fixedPart / M), tone: "ffn" as const },
      { label: "attention over the cache", value: r2((GPT2_COST.layers * 2 * t * GPT2_COST.dModel) / M), tone: "cache" as const },
      { label: "LM head", value: r2((GPT2_COST.dModel * GPT2_COST.vocabSize) / M), tone: "logits" as const },
    ],
  })),
};
export const STEP_CHECK = stepMultiplications(2048, GPT2_COST, true);

const MIB = 1024 ** 2;
const memory = (label: string, shape: Parameters<typeof kvCacheBytes>[0]) => {
  const bytes = kvCacheBytes(shape);
  return { label, parts: [{ label: "keys", value: r2(bytes / 2 / MIB), tone: "attention" as const }, { label: "values", value: r2(bytes / 2 / MIB), tone: "cache" as const }] };
};
export const KV_MEMORY_ROWS = {
  gpt2: kvCacheBytes({ layers: 12, kvHeads: 12, headDim: 64, tokens: 1024 }),
  llama7: kvCacheBytes({ layers: 32, kvHeads: 32, headDim: 128, tokens: 4096 }),
  llama70: kvCacheBytes({ layers: 80, kvHeads: 8, headDim: 128, tokens: 4096 }),
};
export const FIG_KV_MEMORY: LlmFigure = {
  kind: "bars",
  caption: "KV-cache memory for one sequence in fp16: 2 × layers × KV heads × head size × tokens × 2 bytes",
  note: "LLaMA 2 70B uses grouped-query attention (8 KV heads for 64 query heads), so its cache is smaller than the 7B model's despite 80 layers. Memory grows linearly with tokens and with the batch. These are the cache tensors alone; real servers add allocation overhead.",
  unit: "MiB",
  groups: [
    memory("GPT-2 small, 1,024 tokens", { layers: 12, kvHeads: 12, headDim: 64, tokens: 1024 }),
    memory("LLaMA 2 7B, 4,096 tokens", { layers: 32, kvHeads: 32, headDim: 128, tokens: 4096 }),
    memory("LLaMA 2 70B (GQA), 4,096 tokens", { layers: 80, kvHeads: 8, headDim: 128, tokens: 4096 }),
  ],
};

export const TIMING: TimelineModel = { prefillMsPerToken: 0.05, decodeMsPerStep: 20, decodeMsPerContextToken: 0.002 };
const TOKENS_AXIS = [1, ...Array.from({ length: 16 }, (_, i) => 4 * (i + 1))];
const SHORT = illustrativeTimeline(256, 64, TIMING);
const LONG = illustrativeTimeline(4096, 64, TIMING);
export const FIG_LATENCY: LlmFigure = {
  kind: "curves",
  caption: "When each output token arrives (illustrative timing model, not a measurement)",
  note: "Time to first token is the height at token 1: it grows with the prompt because of prefill. Time per output token is the slope afterwards: roughly constant, rising slightly as the context grows.",
  xs: TOKENS_AXIS,
  curves: [
    { label: "256-token prompt", tone: "output", ys: TOKENS_AXIS.map((n) => SHORT[n - 1] ?? 0) },
    { label: "4,096-token prompt", tone: "cache", ys: TOKENS_AXIS.map((n) => LONG[n - 1] ?? 0) },
  ],
  probes: [1, 32, 64].map((x) => ({ x, values: [SHORT[x - 1] ?? 0, LONG[x - 1] ?? 0] })),
};
export const LATENCY_EXAMPLE = { short: SHORT, long: LONG };
