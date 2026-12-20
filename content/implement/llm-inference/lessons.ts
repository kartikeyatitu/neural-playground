/**
 * The LLM Inference Implementation Lab: lesson list, chapters, introduction and the pipeline
 * diagram's stages. Lesson bodies are in ./course-lessons.ts; code comes from the real source
 * (code-snippets.generated.ts). Inline `code` renders as code.
 */
import { MAX_CONTEXT } from "../../../lib/inference/generate";
import type { PipelineStage, TracedCourseIntroduction } from "../types";

export const LI_LESSON_IDS = ["how-this-lab-works", "softmax", "greedy", "temperature", "top-k", "top-p", "sampling", "repetition-penalty", "generation-loop", "kv-cache", "cached-attention", "cost", "latency"] as const;
export type LiLessonId = (typeof LI_LESSON_IDS)[number];

const CHOOSE = "1 · From logits to a token";
const FILTER = "2 · Sampling";
const LOOP = "3 · Generation";
const CACHE = "4 · KV cache and performance";

export const LI_LESSONS: readonly { id: LiLessonId; title: string; summary: string; chapter?: string }[] = [
  { id: "how-this-lab-works", title: "How this lab works", summary: "What you build, how the code runs, what is simplified" },
  { id: "softmax", title: "Logits to probabilities", summary: "A numerically stable softmax", chapter: CHOOSE },
  { id: "greedy", title: "Greedy decoding", summary: "The argmax, ties and suppressed tokens", chapter: CHOOSE },
  { id: "temperature", title: "Temperature", summary: "softmax(z / T), and why T = 0 is refused", chapter: CHOOSE },
  { id: "top-k", title: "Top-k filtering", summary: "Keep k tokens, then renormalise", chapter: FILTER },
  { id: "top-p", title: "Top-p filtering", summary: "Keep tokens until the mass reaches p", chapter: FILTER },
  { id: "sampling", title: "Seeded sampling", summary: "Inverse CDF with a reproducible u", chapter: FILTER },
  { id: "repetition-penalty", title: "Repetition penalty", summary: "÷θ for positive, ×θ for negative logits", chapter: FILTER },
  { id: "generation-loop", title: "The generation loop", summary: "Choose, append, feed back; EOS and budgets", chapter: LOOP },
  { id: "kv-cache", title: "The KV cache", summary: "Create, append, prefill", chapter: CACHE },
  { id: "cached-attention", title: "Cached decoding steps", summary: "One token against the cache, same logits", chapter: CACHE },
  { id: "cost", title: "Compute and memory estimates", summary: "Cache bytes and multiplications per step", chapter: CACHE },
  { id: "latency", title: "Latency metrics", summary: "TTFT, TPOT and throughput", chapter: CACHE },
];

export const LI_PIPELINE: readonly PipelineStage[] = [
  { id: "logits", label: "Logits", fn: "decoderOnlyForward", shape: "[V]" },
  { id: "penalty", label: "Penalty", fn: "applyRepetitionPenalty", shape: "[V]" },
  { id: "softmax", label: "Softmax", fn: "applyTemperature · logitsToProbabilities", shape: "[V]" },
  { id: "filters", label: "Filters", fn: "topKFilter · topPFilter", shape: "[V]" },
  { id: "choose", label: "Choose", fn: "greedyToken · sampleIndex", shape: "1 id" },
  { id: "loop", label: "Loop", fn: "generate", shape: "tokens" },
  { id: "cache", label: "KV cache", fn: "prefill · decodeStep", shape: "L × [t × h·d_k]" },
  { id: "estimates", label: "Estimates", fn: "kvCacheBytes · latencyMetrics", shape: "numbers" },
];

export const LI_INTRODUCTION: TracedCourseIntroduction = {
  problem: [
    "A trained model gives a row of logits for the next token. Generation is everything after that: turn logits into probabilities, optionally reshape and filter them, choose a token greedily or by sampling, append it and repeat until a stop condition. A key–value cache makes the repetition cheap. This course implements each piece in TypeScript and checks that the cached and uncached paths agree.",
    "The model is Module 07's decoder-only stack with synthetic, seeded weights: every logit is real, none is meaningful. What the tests verify is the decoding mechanics: distributions sum to 1, filters keep the right tokens, seeds reproduce runs, and caching changes the work but not the numbers.",
  ],
  build: [
    "`logitsToProbabilities` (stable softmax), `greedyToken`, `applyTemperature`.",
    "`topKFilter`, `topPFilter` and `renormalise`; `sampleIndex` with `seededRandom`; `applyRepetitionPenalty`.",
    "`chooseNextToken` (the whole decoding pipeline) and `generate` (the loop with EOS, budget and context limits).",
    "`createKvCache`, `appendToCache`, `prefill` and `decodeStep`.",
    "`kvCacheBytes`, `stepMultiplications`, `latencyMetrics` and an illustrative timeline.",
  ],
  concepts: [
    { name: "Discriminated unions", why: "`DecodingStrategy` is `{ kind: \"greedy\" } | { kind: \"sample\"; temperature; topK?; topP? }`: greedy cannot carry a temperature, so “T = 0” cannot be expressed by accident." },
    { name: "Injected randomness", why: "`chooseNextToken` receives `random: () => number`; tests pass fixed values, the loop passes `seededRandom(seed)`." },
    { name: "Immutable updates", why: "`appendToCache` returns a new cache sharing old rows, so every step's cache can still be inspected." },
    { name: "Sorting with tie-breaks", why: "`(a, b) => p[b] − p[a] || a − b` sorts by probability and keeps vocabulary order on ties, so filters are reproducible." },
    { name: "Loops with several exits", why: "`for (;;)` with an explicit stop reason makes EOS, budget and context limits visible in the result." },
    { name: "Typed errors", why: "Refusals reuse `AttentionError`: `invalid-scale` for T ≤ 0 or bad p, `fully-masked` when every token is suppressed." },
  ],
  complexity: [
    "V is the vocabulary size, t the context length, L the layers, d = d_model. Decoding functions are O(V) or O(V log V) (sorting); a forward step dominates them.",
    "Auxiliary space is the memory used beyond the inputs and the returned result; total space adds the returned result. Inputs (logits, model weights, the incoming cache) are never counted.",
  ],
  simplified: [
    `A 12-token vocabulary, d_model = 8, two layers, a ${MAX_CONTEXT}-token context; one sequence at a time.`,
    "Synthetic, seeded weights: generations are meaningless. <pad> and <bos> are suppressed, as real decoders suppress special tokens.",
    "Costs count large matrix multiplications only; timelines use an illustrative cost model. No beam search, batching, paged caches or speculative decoding.",
  ],
};
