import { generationMultiplications, latencyMetrics } from "../../lib/inference/cost";
import { GPT2_COST } from "../llm-inference/example-data";
import {
  FIG_CACHE_RUN,
  FIG_CACHE_WEIGHTS,
  FIG_CACHED_ATTENTION,
  FIG_EOS_RUN,
  FIG_GREEDY_LOOP,
  FIG_KV_MEMORY,
  FIG_LATENCY,
  FIG_LOGITS,
  FIG_LOOP_DIAGRAM,
  FIG_PENALTY,
  FIG_PENALTY_GEN,
  FIG_PREFILL_DECODE,
  FIG_SAMPLED_RUN,
  FIG_SAMPLING_CDF,
  FIG_SOFTMAX,
  FIG_STEP_COST,
  FIG_SUPPRESS,
  FIG_TEMPERATURE,
  FIG_TEMPERATURE_CURVE,
  FIG_TOP_K,
  FIG_TOP_P,
  FIG_TOP_P_ADAPTS,
  KV_MEMORY_ROWS,
  LATENCY_EXAMPLE,
  SEED_ROWS,
} from "../llm-inference/lesson-figures";
import type { LlmFigure } from "../llm/figure-types";
import type { Lesson, LessonBlock, LessonChapter, LessonSection } from "./types";

/**
 * Learn content for Module 08: LLM Inference. Every distribution, generation run and cache step is
 * computed by lib/inference on the synthetic decoder-only model of Module 07 (seeded, never
 * trained: outputs carry no meaning). Costs use GPT-2 small's and LLaMA 2's published sizes.
 *
 * Sources (checked): Holtzman et al. (2020) “The Curious Case of Neural Text Degeneration” (top-p,
 * degeneration of greedy and beam search); Fan et al. (2018) “Hierarchical Neural Story
 * Generation” (top-k sampling); Ackley, Hinton & Sejnowski (1985) on temperature in Boltzmann
 * distributions; Keskar et al. (2019) “CTRL” §4.1 (repetition penalty); Radford et al. (2019)
 * GPT-2 report; Touvron et al. (2023) “Llama 2” (sizes, grouped-query attention); Ainslie et al.
 * (2023) “GQA”; Pope et al. (2022) “Efficiently Scaling Transformer Inference” (KV cache, prefill
 * and decode); Hugging Face Transformers generation documentation (logits processors, order of
 * temperature, top-k, top-p, suppress_tokens).
 */

const figure = (f: LlmFigure): LessonBlock => ({ type: "llm", figure: f });
const LAB = "/learn/llm-inference/experiment";
const COURSE = "/learn/llm-inference/implement";
const fmt = (v: number) => v.toLocaleString("en-US");
const MIB = 1024 ** 2;
const TOTALS = generationMultiplications(256, 256, GPT2_COST);
const SHORT = latencyMetrics(LATENCY_EXAMPLE.short);
const LONG = latencyMetrics(LATENCY_EXAMPLE.long);
const ms = (v: number | null) => (v === null ? "—" : `${v.toFixed(1)} ms`);

const SECTIONS: readonly LessonSection[] = [
  {
    id: "logits",
    title: "Logits: the model's raw scores",
    objective: "Explain what a language model outputs at each step and what its shape is.",
    blocks: [
      { type: "paragraph", text: "A decoder-only model (Module 07) reads a sequence and produces, at every position, one score per vocabulary word for the token that comes next. These scores are logits: unbounded real numbers, [n × V] for n positions and a vocabulary of V. During generation only the last row matters, because it is the only position whose next token is unknown." },
      figure(FIG_LOGITS),
      { type: "paragraph", text: "Logits are not probabilities. They can be negative, they do not sum to anything in particular, and adding the same number to all of them changes nothing about which word is preferred. Turning them into a probability distribution, and then into one chosen token, is the subject of this module." },
      { type: "related", items: [{ label: "Explore logits, softmax and temperature", href: `${LAB}#softmax`, kind: "experiment" }, { label: "Implement logits to probabilities", href: `${COURSE}#softmax`, kind: "implement" }] },
      { type: "check", questions: [{ question: "A model with V = 50,257 reads a prompt of 10 tokens. Which logits decide the 11th token?", options: ["The last row: 50,257 numbers", "All 10 rows, averaged", "The first row", "10 numbers, one per position"], answer: 0, explanation: "Row i predicts token i + 1." }] },
    ],
  },
  {
    id: "softmax",
    title: "From logits to probabilities: stable softmax",
    objective: "Compute softmax without overflow and explain why only differences between logits matter.",
    blocks: [
      { type: "formula", caption: "Softmax", expression: "pᵢ = exp(zᵢ) / Σⱼ exp(zⱼ) = exp(zᵢ − max z) / Σⱼ exp(zⱼ − max z)", where: [{ symbol: "zᵢ", meaning: "the logit of word i" }, { symbol: "max z", meaning: "the largest logit, subtracted for stability" }] },
      figure(FIG_SOFTMAX),
      { type: "paragraph", text: "Subtracting the largest logit leaves every probability unchanged (the factor exp(−max z) cancels) but keeps every exponent at or below 0, so exp never overflows. This is the same stable softmax as Module 05's attention; it is reused here." },
      figure(FIG_SUPPRESS),
      { type: "paragraph", text: "Before choosing, generation code can remove tokens that should not be produced. Here those are padding and the start token: their probability becomes 0 and the rest is renormalised (computed as a softmax over the allowed tokens only). Hugging Face calls this suppress_tokens. Which tokens to suppress depends on the model and the task: a chat model might suppress some special tokens but must be allowed to produce its end-of-turn token. This untrained model happens to put a lot of mass on <bos>, which makes the step visible." },
      { type: "related", items: [{ label: "Edit logits and watch the distribution", href: `${LAB}#softmax`, kind: "experiment" }, { label: "Implement stable softmax", href: `${COURSE}#softmax`, kind: "implement" }] },
      { type: "check", questions: [{ question: "Logits [1000, 1001] give the same probabilities as…", options: ["[0, 1]", "[1, 1000]", "[1000, 1000]", "[0, 1001]"], answer: 0, explanation: "Only differences matter." }] },
    ],
  },
  {
    id: "greedy",
    title: "Greedy decoding",
    objective: "Describe greedy decoding, its determinism and its typical failure.",
    blocks: [
      { type: "paragraph", text: "Greedy decoding always takes the most probable token: the argmax of the logits (softmax does not change the order, so it can be skipped). It needs no randomness and no temperature, so the same prompt always gives the same output. That makes it a common choice for tasks with one expected answer, such as extraction or short completions. Note that it picks what the model finds most probable, which is not the same as what is true: greedy decoding does not make a model factually correct." },
      figure(FIG_GREEDY_LOOP),
      { type: "paragraph", text: "The loop above shows a behaviour greedy decoding CAN produce: once the most probable next token leads back to a familiar state, it may repeat forever. Be careful with the evidence, though: this model is small, synthetic and untrained, so its loop only illustrates the mechanism and is not evidence about trained language models. For trained models, Holtzman et al. (2020) report that maximisation-based decoding (greedy and beam search) often produces repetitive, bland text in open-ended generation. Sampling strategies and repetition penalties are common remedies." },
      { type: "callout", tone: "note", title: "Greedy is not “temperature 0”", text: "Dividing logits by T = 0 is undefined. Libraries that accept T = 0 quietly switch to greedy decoding; this library makes greedy a separate strategy and refuses T ≤ 0." },
      { type: "related", items: [{ label: "Compare greedy with sampling", href: `${LAB}#strategies`, kind: "experiment" }, { label: "Implement greedy decoding", href: `${COURSE}#greedy`, kind: "implement" }] },
      { type: "check", questions: [{ question: "Two runs of greedy decoding on the same prompt and model…", options: ["always give the same text", "differ by seed", "differ by temperature", "always differ"], answer: 0, explanation: "No randomness is involved." }] },
    ],
  },
  {
    id: "temperature",
    title: "Temperature",
    objective: "Explain how dividing logits by T sharpens or flattens the distribution.",
    blocks: [
      { type: "formula", caption: "Temperature", expression: "p_T(i) = softmax(z / T)ᵢ,   T > 0", where: [{ symbol: "T < 1", meaning: "sharper: the top token gains" }, { symbol: "T > 1", meaning: "flatter: unlikely tokens gain" }] },
      figure(FIG_TEMPERATURE),
      figure(FIG_TEMPERATURE_CURVE),
      { type: "paragraph", text: "Dividing by T scales every difference between logits by 1/T. Small T exaggerates differences, so probability concentrates on the largest logit; large T shrinks them, so the distribution approaches uniform. Two details matter. First, if several tokens tie for the largest logit, the low-temperature limit splits the probability equally between them instead of becoming one-hot (logits [3, 3, 0] at T = 0.01 give 50% / 50% / ≈0). Second, a small temperature is still sampling: unlikely tokens keep a tiny but non-zero chance, and ties are broken at random, so low-temperature output is not guaranteed to be deterministic. Only greedy decoding (or a fixed seed) is. The ranking never changes, so the greedy choice is the same at every temperature. The name comes from statistical physics (Boltzmann distributions)." },
      { type: "related", items: [{ label: "Move the temperature slider", href: `${LAB}#softmax`, kind: "experiment" }, { label: "Implement temperature", href: `${COURSE}#temperature`, kind: "implement" }] },
      { type: "check", questions: [{ question: "What happens to the most likely token's probability as T increases above 1?", options: ["It decreases", "It increases", "It stays the same", "It becomes 0"], answer: 0, explanation: "The distribution flattens." }] },
    ],
  },
  {
    id: "top-k",
    title: "Top-k sampling",
    objective: "Filter a distribution to its k most probable tokens and renormalise.",
    blocks: [
      figure(FIG_TOP_K),
      { type: "paragraph", text: "Sampling from the full distribution occasionally picks a very unlikely token, and one bad token can derail the rest of the text. Top-k sampling (Fan et al., 2018) keeps only the k most probable tokens, sets the others to 0, and divides the kept probabilities by their sum so they add up to 1 again. k = 1 is greedy decoding; k = V is no filtering." },
      { type: "paragraph", text: "Ties at the boundary need a rule; this library keeps the lower vocabulary index, so results are reproducible." },
      { type: "related", items: [{ label: "Try top-k and top-p together", href: `${LAB}#filters`, kind: "experiment" }, { label: "Implement top-k", href: `${COURSE}#top-k`, kind: "implement" }] },
      { type: "check", questions: [{ question: "After top-k filtering the kept probabilities sum to…", options: ["1, after renormalising", "less than 1", "k", "the original total"], answer: 0, explanation: "They are divided by the kept mass." }] },
    ],
  },
  {
    id: "top-p",
    title: "Top-p (nucleus) sampling",
    objective: "Filter to the smallest set of tokens whose probability reaches p, including the crossing token.",
    blocks: [
      figure(FIG_TOP_P),
      { type: "paragraph", text: "Top-p sampling (Holtzman et al., 2020) sorts tokens by probability and keeps adding them until the kept mass reaches p. The token that pushes the total over p is kept; the ones after it are dropped. The kept probabilities are then renormalised. p = 1 keeps everything; a very small p keeps only the top token." },
      figure(FIG_TOP_P_ADAPTS),
      { type: "paragraph", text: "Unlike top-k, top-p adapts to the shape of the distribution: when the model is confident a few tokens already reach p; when it is unsure many are needed. Implementations apply temperature first, then top-k, then top-p, as here." },
      { type: "related", items: [{ label: "Watch the nucleus change with p", href: `${LAB}#filters`, kind: "experiment" }, { label: "Implement top-p", href: `${COURSE}#top-p`, kind: "implement" }] },
      { type: "check", questions: [{ question: "Sorted probabilities 0.5, 0.3, 0.15, 0.05 with p = 0.6. Which tokens are kept?", options: ["The first two", "Only the first", "The first three", "All four"], answer: 0, explanation: "0.5 < 0.6, so the 0.3 token is added and crosses p." }] },
    ],
  },
  {
    id: "seeded-sampling",
    title: "Drawing a token, reproducibly",
    objective: "Sample from a distribution with a uniform number, and make runs repeatable with a seed.",
    blocks: [
      figure(FIG_SAMPLING_CDF),
      { type: "paragraph", text: "To sample, draw u uniformly from [0, 1) and walk through the tokens adding their probabilities; the first token at which the running total exceeds u is chosen. Each token is chosen with exactly its probability. Tokens filtered to 0 can never be chosen." },
      { type: "table", caption: "The same prompt and settings (T = 1.2, top-p 0.9) with four seeds", columns: ["Seed", "Generated", "Stopped by"], rows: SEED_ROWS },
      { type: "paragraph", text: "A seeded pseudo-random generator (here mulberry32) produces the same u values for the same seed, so a sampled run can be reproduced exactly, which is essential for tests, debugging and comparisons. Different seeds explore different continuations." },
      { type: "related", items: [{ label: "Change the seed and step through draws", href: `${LAB}#strategies`, kind: "experiment" }, { label: "Implement seeded sampling", href: `${COURSE}#sampling`, kind: "implement" }] },
      { type: "check", questions: [{ question: "Probabilities [0.5, 0, 0.5] and u = 0.5. Which token is drawn?", options: ["Token 2", "Token 0", "Token 1", "None"], answer: 0, explanation: "The total reaches 0.5 at token 0 (not above u), skips token 1 (probability 0), and exceeds u at token 2." }] },
    ],
  },
  {
    id: "repetition-penalty",
    title: "Repetition penalty",
    objective: "Apply the CTRL repetition penalty and explain its sign convention.",
    blocks: [
      { type: "formula", caption: "Repetition penalty (Keskar et al., 2019)", expression: "z′ᵢ = zᵢ / θ if zᵢ > 0,   zᵢ · θ otherwise      (for every token i already in the context)", where: [{ symbol: "θ", meaning: "the penalty; 1 = off, typical 1.1–1.3" }] },
      figure(FIG_PENALTY),
      { type: "paragraph", text: "Dividing a negative logit by θ would RAISE it, so negative logits are multiplied instead: with θ > 1 a seen token always becomes less likely. Each token is penalised once however often it appeared. This is the convention of the CTRL paper and of Hugging Face's RepetitionPenaltyLogitsProcessor; frequency and presence penalties in some APIs are different, additive formulas." },
      figure(FIG_PENALTY_GEN),
      { type: "related", items: [{ label: "Adjust the penalty", href: `${LAB}#penalty`, kind: "experiment" }, { label: "Implement the repetition penalty", href: `${COURSE}#repetition-penalty`, kind: "implement" }] },
      { type: "check", questions: [{ question: "With θ = 2, a seen token's logit of −1 becomes…", options: ["−2", "−0.5", "1", "−1"], answer: 0, explanation: "Negative logits are multiplied." }] },
    ],
  },
  {
    id: "autoregressive-loop",
    title: "The autoregressive generation loop",
    objective: "Describe the loop that turns a prompt into a continuation, one token at a time.",
    blocks: [
      figure(FIG_LOOP_DIAGRAM),
      { type: "paragraph", text: "Generation is a loop: run the model on the sequence so far, take the last logits, apply the penalty and filters, choose a token, append it, repeat. Each new token depends on all earlier ones, including the model's own previous choices, so the steps cannot run in parallel. This is the opposite of teacher-forced training (Module 07), where the true tokens are known and every position is computed at once." },
      figure(FIG_SAMPLED_RUN),
      { type: "related", items: [{ label: "Step through a generation", href: `${LAB}#loop`, kind: "experiment" }, { label: "Implement the generation loop", href: `${COURSE}#generation-loop`, kind: "implement" }] },
      { type: "check", questions: [{ question: "Why can't the tokens of one sequence be generated in parallel?", options: ["Each token is an input to the next step", "GPUs are sequential", "Softmax is sequential", "The cache forbids it"], answer: 0, explanation: "Autoregressive dependence." }] },
    ],
  },
  {
    id: "stopping",
    title: "Stopping: EOS, token budgets and context limits",
    objective: "Name the conditions that end generation and what each protects against.",
    blocks: [
      figure(FIG_EOS_RUN),
      { type: "list", items: ["End-of-sequence: the model chooses a special token (here <eos>) meaning “done”. It is usually kept in the output and then stripped.", "Token budget: at most max_new_tokens are generated, bounding time and cost even if <eos> never comes.", "Context limit: the prompt plus the output cannot exceed the model's context window (32 tokens in this lab; thousands in real models).", "Stop sequences: applications often also stop at chosen strings, which is a check on the decoded text outside the model."] },
      { type: "related", items: [{ label: "Set EOS and the token budget", href: `${LAB}#loop`, kind: "experiment" }, { label: "Implement stopping rules", href: `${COURSE}#generation-loop`, kind: "implement" }] },
      { type: "check", questions: [{ question: "A model never generates <eos>. What ends generation?", options: ["The token budget or the context limit", "Nothing: it runs forever", "The temperature", "The KV cache"], answer: 0, explanation: "Those bounds always apply." }] },
    ],
  },
  {
    id: "decoding-comparison",
    title: "Choosing a decoding strategy",
    objective: "Match decoding settings to tasks.",
    blocks: [
      {
        type: "table",
        caption: "Common settings (starting points, not rules)",
        columns: ["Goal", "Strategy", "Why"],
        rows: [
          ["One expected answer (extraction, classification, code completion)", "greedy (or a low T with a fixed seed)", "the model's most probable output; reproducible, not guaranteed correct"],
          ["Natural, varied text", "T ≈ 0.7–1.0 with top-p ≈ 0.9", "removes the unreliable tail, keeps variety"],
          ["Brainstorming", "higher T, top-p ≈ 0.95", "more diverse choices"],
          ["Avoiding loops", "repetition penalty ≈ 1.1–1.3", "discourages seen tokens"],
          ["Reproducible experiments", "fixed seed", "same draws every run"],
        ],
      },
      { type: "paragraph", text: "Beam search, which keeps several candidate sequences and returns the most probable whole sequence, is common for translation but tends to produce bland open-ended text (Holtzman et al., 2020); it is outside this module." },
      { type: "related", items: [{ label: "Compare strategies on the same prompt", href: `${LAB}#strategies`, kind: "experiment" }, { label: "Implement the decoding pipeline", href: `${COURSE}#sampling`, kind: "implement" }] },
      { type: "check", questions: [{ question: "Which setting suits extracting a date from a document?", options: ["Greedy decoding", "T = 1.5", "top-p = 0.99 at T = 2", "A random seed per call"], answer: 0, explanation: "One expected answer: be reproducible and take the model's most probable output. That still does not guarantee the date is right; check it against the document." }] },
    ],
  },
  {
    id: "kv-cache",
    title: "The KV cache",
    objective: "Explain what the key–value cache stores and why it speeds up generation.",
    blocks: [
      { type: "paragraph", text: "Without a cache, every step re-runs the model on the whole sequence: for every earlier position it recomputes the hidden representations in every layer and their key and value projections, although none of them has changed. They cannot change, because a causal model never lets later tokens influence earlier positions. A KV cache stores each layer's keys and values once and reuses them, so a step only computes the new token's representations." },
      figure(FIG_PREFILL_DECODE),
      figure(FIG_CACHE_RUN),
      { type: "paragraph", text: "Generation then has two phases. Prefill runs the prompt through the model once, in parallel, and fills the cache. Decode processes one new token per step: compute its query, key and value, append the key and value, attend, and produce the next logits. The cached and uncached computations give the same numbers (this lab checks they agree to 10⁻¹⁰)." },
      { type: "related", items: [{ label: "Watch the cache grow", href: `${LAB}#cache`, kind: "experiment" }, { label: "Implement the KV cache", href: `${COURSE}#kv-cache`, kind: "implement" }] },
      { type: "check", questions: [{ question: "Why may the keys and values of earlier positions be cached?", options: ["Causal attention means later tokens never change them", "They are random", "They are trained", "Softmax is linear"], answer: 0, explanation: "Causal isolation (Module 07)." }] },
    ],
  },
  {
    id: "cached-attention",
    title: "Cached attention still reads the whole context",
    objective: "State exactly what the KV cache saves and what it does not.",
    blocks: [
      figure(FIG_CACHED_ATTENTION),
      figure(FIG_CACHE_WEIGHTS),
      { type: "paragraph", text: "The cache does NOT remove attention over the growing context. The new token's query is still scored against every cached key, and the weighted sum still reads every cached value, so at step t attention costs about 2·t·d multiplications per layer and its weights are [1 × t]. What the cache avoids is recomputing the earlier positions' representations: their projections, feed-forward networks and their own attention, which without a cache would be repeated at every step." },
      { type: "callout", tone: "caution", title: "Long contexts are still expensive", text: "Per-token decoding cost and cache memory both grow linearly with the context. Techniques such as sliding-window attention, grouped-query attention and cache quantisation reduce them; they do not come for free from the cache itself." },
      { type: "related", items: [{ label: "Compare cached and uncached steps", href: `${LAB}#cache`, kind: "experiment" }, { label: "Implement cached attention", href: `${COURSE}#cached-attention`, kind: "implement" }] },
      { type: "check", questions: [{ question: "With a KV cache, the attention weights of the new token at step t are…", options: ["[1 × t]", "[t × t]", "[1 × 1]", "[t × 1]"], answer: 0, explanation: "One query, all t keys." }] },
    ],
  },
  {
    id: "cost-memory",
    title: "Compute and memory",
    objective: "Estimate the cost of a decoding step and the size of a KV cache.",
    blocks: [
      figure(FIG_STEP_COST),
      { type: "paragraph", text: `For GPT-2 small, generating 256 tokens after a 256-token prompt takes about ${fmt(Math.round(TOTALS.cached / 1e9))} billion multiplications with a cache and ${fmt(Math.round(TOTALS.uncached / 1e9))} billion without: ${TOTALS.speedup.toFixed(0)}× fewer. These are illustrative estimates, not measured benchmarks: they count only the large matrix products and leave out norms, softmax, memory traffic and hardware effects, which often dominate real decoding speed.` },
      { type: "formula", caption: "KV-cache size", expression: "bytes = 2 × layers × kv_heads × d_head × tokens × batch × bytes_per_value", where: [{ symbol: "2", meaning: "keys and values" }, { symbol: "bytes_per_value", meaning: "2 for fp16/bf16" }] },
      figure(FIG_KV_MEMORY),
      { type: "paragraph", text: `LLaMA 2 7B needs ${fmt(KV_MEMORY_ROWS.llama7 / MIB)} MiB of cache for one 4,096-token sequence, and a batch of 8 needs 8 times as much. That is why serving systems care about cache memory as much as about weights, and why grouped-query attention (LLaMA 2 70B: ${fmt(KV_MEMORY_ROWS.llama70 / MIB)} MiB despite 80 layers) and paged caches matter.` },
      { type: "related", items: [{ label: "Estimate cost and memory", href: `${LAB}#performance`, kind: "experiment" }, { label: "Implement the estimates", href: `${COURSE}#cost`, kind: "implement" }] },
      { type: "check", questions: [{ question: "Doubling the context length doubles which of these?", options: ["The KV-cache memory", "The number of parameters", "The vocabulary", "The size of each key"], answer: 0, explanation: "Memory is linear in tokens." }] },
    ],
  },
  {
    id: "latency",
    title: "Latency and throughput: TTFT, TPOT, tokens per second",
    objective: "Define the latency metrics of LLM serving and relate them to prefill and decode.",
    blocks: [
      { type: "definitions", items: [{ term: "Time to first token (TTFT)", definition: "From the request to the first output token: queueing plus prefill. It grows with the prompt length." }, { term: "Time per output token (TPOT)", definition: "The average gap between later tokens, (t_last − t_first) / (N − 1): one decode step each. Also called inter-token latency." }, { term: "Throughput", definition: "Tokens produced per second: for one request N / total time; for a server, summed over all requests in a batch." }] },
      figure(FIG_LATENCY),
      { type: "paragraph", text: `In this illustrative timing model, a 256-token prompt gives TTFT ${ms(SHORT.ttftMs)} and TPOT ${ms(SHORT.tpotMs)}; a 4,096-token prompt gives TTFT ${ms(LONG.ttftMs)} and TPOT ${ms(LONG.tpotMs)}. Prefill is parallel, so each prompt token is cheap; decode is sequential, so each output token pays a full step. Batching many requests raises a server's throughput but can lengthen each request's TPOT.` },
      { type: "related", items: [{ label: "Change prompt length and timings", href: `${LAB}#performance`, kind: "experiment" }, { label: "Implement latency metrics", href: `${COURSE}#latency`, kind: "implement" }] },
      { type: "check", questions: [{ question: "Which metric does a much longer prompt mostly increase?", options: ["Time to first token", "Vocabulary size", "The number of layers", "Top-p"], answer: 0, explanation: "Prefill processes the whole prompt before the first token." }] },
    ],
  },
];

const CHAPTERS: readonly LessonChapter[] = [
  { title: "From logits to a choice", sectionIds: ["logits", "softmax", "greedy"] },
  { title: "Sampling", sectionIds: ["temperature", "top-k", "top-p", "seeded-sampling", "repetition-penalty"] },
  { title: "Generating text", sectionIds: ["autoregressive-loop", "stopping", "decoding-comparison"] },
  { title: "Fast inference", sectionIds: ["kv-cache", "cached-attention", "cost-memory", "latency"] },
];

export const llmInferenceLesson: Lesson = {
  moduleId: "llm-inference",
  sections: SECTIONS,
  chapters: CHAPTERS,
  summary: [
    "At each step a decoder-only model outputs logits for the next token; only the last position's row is needed during generation.",
    "Stable softmax subtracts the largest logit before exponentiating; only differences between logits matter.",
    "Greedy decoding takes the argmax: deterministic and the model's most probable choice, but not a guarantee of correctness, and it can repeat itself. It is a separate strategy, not temperature 0.",
    "Low temperature concentrates probability on the top token but is still sampling: not guaranteed deterministic, and tied top logits share the probability.",
    "Temperature divides logits by T > 0: T < 1 sharpens, T > 1 flattens, the ranking never changes.",
    "Top-k keeps the k most probable tokens; top-p keeps tokens until their mass reaches p, including the one that crosses it; both renormalise.",
    "Seeded inverse-CDF sampling makes sampled runs reproducible; a repetition penalty divides positive and multiplies negative logits of seen tokens.",
    "Generation loops until <eos>, a token budget or the context limit.",
    "A KV cache stores each layer's keys and values so a step computes only the new token's representations; the new query still attends to every cached position.",
    "Cache memory is 2 × layers × KV heads × head size × tokens × bytes; TTFT is dominated by prefill, TPOT by one decode step.",
  ],
};
