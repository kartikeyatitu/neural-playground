/**
 * Written content for the LLM Inference Implement lessons. Code is never written here: lessons
 * name snippets of the real source, and every worked example and code trace is computed by
 * lib/inference on the synthetic Module 07 model when this module loads. Inline `code` renders as code.
 */
import { decoderOnlyForward } from "../../../lib/architectures/architectures";
import { AttentionError } from "../../../lib/attention/errors";
import { num, row } from "../../../lib/attention-course/runtime";
import { illustrativeTimeline, kvCacheBytes, latencyMetrics, stepMultiplications } from "../../../lib/inference/cost";
import { generate } from "../../../lib/inference/generate";
import { appendToCache, cacheLength, createKvCache, decodeStep, prefill } from "../../../lib/inference/kv-cache";
import { allowedProbabilities, applyRepetitionPenalty, applyTemperature, greedyToken, logitsToProbabilities, rankTokens, sampleIndex, topKFilter, topPFilter } from "../../../lib/inference/sampling";
import type { LiCourseLessonId } from "../../../lib/inference-course/registry";
import { seededRandom } from "../../../lib/transformer/random";
import { llmInferenceLesson } from "../../lessons/llm-inference";
import type { TensorData } from "../../lessons/types";
import { EOS, MODEL, NEXT_LOGITS, PROMPT, SUPPRESS, VOCAB, decoding, ids, words } from "../../llm-inference/example-data";
import type { QuizQuestion, TraceTensor, TracedLessonContent } from "../types";

type Content = TracedLessonContent<LiCourseLessonId>;
const LEARN = "/learn/llm-inference";
const LAB = "/learn/llm-inference/experiment";

function arrange(questions: readonly QuizQuestion[]): QuizQuestion[] {
  return questions.map((q, i) => {
    const n = q.options.length;
    const shift = (i * 3 + 1) % n;
    return { ...q, options: [...q.options.slice(shift), ...q.options.slice(0, shift)], answer: (q.answer - shift + n) % n };
  });
}
const errorText = (run: () => unknown) => {
  try {
    run();
    return "accepted";
  } catch (error) {
    return error instanceof AttentionError ? `${error.problem}: ${error.message}` : "error";
  }
};
const tt = (name: string, values: readonly (readonly number[])[], rows: readonly string[], columns: readonly string[], extra: Partial<TraceTensor> = {}, digits = 3): TraceTensor => ({
  tensor: { name, values, rowLabels: rows, columnLabels: columns, digits } satisfies TensorData,
  ...extra,
});
const vrow = (name: string, values: readonly number[], columns: readonly string[] = VOCAB, extra: Partial<TraceTensor> = {}, digits = 3) => tt(name, [values], [name], columns, extra, digits);
const pct = (p: number) => `${(100 * p).toFixed(1)}%`;
const related = (section: string, lab: string, labLabel: string) => [
  { label: `Learn: ${llmInferenceLesson.sections.find((s) => s.id === section)?.title ?? section}`, href: `${LEARN}#${section}` },
  { label: `Experiment: ${labLabel}`, href: `${LAB}#${lab}` },
];

const ALLOWED = VOCAB.map((_, i) => !SUPPRESS.includes(i));
const Z = NEXT_LOGITS;
const MAX = Math.max(...Z);
const P_ALL = logitsToProbabilities(Z);
const P = allowedProbabilities(Z, ALLOWED);
const RANKED = rankTokens(P);
const name = (i: number) => VOCAB[i] ?? "?";
const GREEDY = greedyToken(Z, ALLOWED);

// ── 1. Softmax ───────────────────────────────────────────────────────────────

const SOFTMAX: Content = {
  id: "softmax",
  objectives: ["Turn a row of logits into a probability distribution without overflow.", "Explain why subtracting the maximum changes nothing mathematically.", "Validate logits before computing."],
  concept: [
    "softmax(z)ᵢ = exp(zᵢ) / Σⱼ exp(zⱼ). Computed directly, exp(1000) is ∞ in floating point and the result is NaN. Subtracting the largest logit first multiplies every term by the same exp(−max z), which cancels in the division, and keeps every exponent ≤ 0.",
    "`logitsToProbabilities` checks that the logits are non-empty and finite, then reuses Module 05's stable `softmax`: one tested implementation for attention weights and next-token probabilities.",
  ],
  connection: "The Learn lesson's “From logits to probabilities” section steps through this; the lab's softmax explorer shows every intermediate for logits you type.",
  formula: { caption: "Stable softmax", expression: "pᵢ = exp(zᵢ − max z) / Σⱼ exp(zⱼ − max z)", where: [{ symbol: "z", meaning: "logits, [V]" }, { symbol: "p", meaning: "probabilities, [V], summing to 1" }] },
  shapes: [
    ["logits", "[V]", "the last position's row"],
    ["probabilities", "[V]", "non-negative, sum 1"],
  ],
  diagram: { caption: "Softmax turns scores into a distribution.", highlight: ["logits", "softmax"] },
  worked: [
    { label: "logits (prompt “<bos> the cat”)", working: "from decoderOnlyForward", result: row(Z) },
    { label: "max z", working: `logit of “${name(Z.indexOf(MAX))}”`, result: num(MAX) },
    { label: "exp(z − max z)", working: "every value ≤ 1", result: row(Z.map((z) => Math.exp(z - MAX))) },
    { label: "p", working: "divide by the sum", result: row(P_ALL) },
    { label: "z + 1000", working: "the same distribution", result: row(logitsToProbabilities(Z.map((z) => z + 1000))) },
    { label: "[1, NaN]", working: "", result: errorText(() => logitsToProbabilities([1, Number.NaN])) },
  ],
  trace: {
    snippet: "softmax-v2",
    caption: "A stable softmax on the model's logits",
    steps: [
      { line: "const max = Math.max(...z);", title: "Find the maximum", note: `max z = ${num(MAX)}.`, tensors: [vrow("z", Z, VOCAB, { highlightColumn: Z.indexOf(MAX) }, 2)] },
      { line: "const exps = z.map((v) => Math.exp(v - max));", title: "Shifted exponentials", note: "The largest becomes exactly 1.", tensors: [vrow("exp(z − max)", Z.map((z) => Math.exp(z - MAX)))] },
      { line: "const total = exps.reduce((s, e) => s + e, 0);", title: "Sum", note: "At least 1.", tensors: [], values: [{ label: "Σ", value: num(Z.reduce((s, z) => s + Math.exp(z - MAX), 0)) }] },
      { line: "return exps.map((e) => e / total);", title: "Normalise", note: "A distribution over 12 tokens.", tensors: [vrow("p", P_ALL)] },
    ],
  },
  interpretation: "This untrained model puts most mass on <bos>; generation suppresses it, as the next lessons show.",
  code: [
    { snippet: "logits-to-probabilities", caption: "logitsToProbabilities (lib/inference/sampling.ts)" },
    { snippet: "softmax", caption: "softmax (lib/attention/softmax.ts)" },
  ],
  walkthrough: [
    { snippet: "logits-to-probabilities", line: "assertLogits(logits);", explanation: "Non-empty and finite: NaN or ±∞ would poison every probability." },
    { snippet: "logits-to-probabilities", line: "return softmax(logits);", explanation: "Reuses the attention module's stable softmax." },
    { snippet: "softmax", line: "return softmaxWorking(values).weights;", explanation: "softmaxWorking subtracts the maximum and keeps every intermediate." },
    { snippet: "softmax-v2", line: "const max = Math.max(...z);", explanation: "The spread operator passes the array as arguments (fine for V = 12; real vocabularies use a loop)." },
    { snippet: "softmax-v2", line: "return exps.map((e) => e / total);", explanation: "Dividing by the sum makes the values add up to 1." },
  ],
  sharedCode: [],
  concepts: [
    { name: "Floating-point range", why: "exp overflows above about 709; shifting keeps arguments ≤ 0." },
    { name: "reduce", why: "The sum of exponentials is a fold." },
    { name: "Validation first", why: "`assertLogits` refuses bad input before any arithmetic." },
  ],
  complexity: { time: "O(V): one pass for the max, one for exp, one for the sum, one to divide.", auxiliary: "O(V) for the exponentials (they become the result).", total: "O(V) returned; the logits are an input.", note: "Negligible next to the forward pass that produced the logits." },
  mistakes: [
    { mistake: "exp of raw logits", consequence: "∞ / ∞ = NaN for large logits." },
    { mistake: "Subtracting the minimum", consequence: "Exponents can still be huge." },
    { mistake: "Forgetting to divide by the sum", consequence: "Not a distribution." },
  ],
  related: related("softmax", "softmax", "Logits, softmax and temperature"),
  quiz: arrange([
    { question: "softmax([1000, 1001]) equals softmax of…", options: ["[0, 1]", "[1000, 1000]", "[1, 1000]", "[0, 1001]"], answer: 0, explanation: "Only differences matter." },
    { question: "Why subtract max z?", options: ["Every exponent ≤ 0, so no overflow", "To make probabilities positive", "To sort them", "To apply temperature"], answer: 0, explanation: "Stability." },
    { question: "softmax of 12 logits returns…", options: ["12 numbers summing to 1", "one number", "12 logits", "the argmax"], answer: 0, explanation: "A distribution." },
    { question: "Which input is refused?", options: ["[1, NaN]", "[−5, 5]", "[0]", "[1000, 1001]"], answer: 0, explanation: "Non-finite." },
  ]),
};

// ── 2. Greedy ────────────────────────────────────────────────────────────────

const GREEDY_LESSON: Content = {
  id: "greedy",
  objectives: ["Return the index of the largest logit, the first on a tie.", "Skip suppressed tokens.", "Explain why greedy needs no softmax and no temperature."],
  concept: [
    "Greedy decoding picks argmax over the logits. Softmax and division by a positive temperature keep the order, so the argmax of logits, probabilities or tempered probabilities is the same token: the cheapest path is to skip them.",
    "An optional `allowed` mask skips special tokens such as <pad> and <bos>. Ties go to the lowest index (strict >), so results do not depend on iteration accidents. If nothing is allowed the function refuses with `fully-masked` rather than returning a bogus index.",
  ],
  connection: "The Learn lesson's “Greedy decoding” section shows its determinism and its loops; the lab's strategies explorer compares it with sampling.",
  formula: { caption: "Greedy decoding", expression: "ŷ = argmax over allowed i of zᵢ", where: [{ symbol: "z", meaning: "logits" }, { symbol: "allowed", meaning: "not suppressed" }] },
  shapes: [
    ["logits", "[V]", "scores"],
    ["allowed", "[V] booleans (optional)", "false = suppressed"],
    ["result", "1 index", "0 … V − 1"],
  ],
  diagram: { caption: "Greedy: choose the argmax.", highlight: ["choose"] },
  worked: [
    { label: "argmax of all logits", working: "no suppression", result: `${greedyToken(Z)} (“${name(greedyToken(Z))}”)` },
    { label: "allowed", working: "<pad>, <bos> suppressed", result: ALLOWED.map((a) => (a ? "✓" : "✗")).join(" ") },
    { label: "argmax of allowed", working: "", result: `${GREEDY} (“${name(GREEDY)}”)` },
    { label: "after T = 0.3", working: "order unchanged", result: String(greedyToken(applyTemperature(Z, 0.3), ALLOWED)) },
    { label: "[3, 1, 3]", working: "tie", result: String(greedyToken([3, 1, 3])) },
    { label: "all suppressed", working: "", result: errorText(() => greedyToken([1, 2], [false, false])) },
  ],
  trace: {
    snippet: "greedy",
    caption: "greedyToken(logits, allowed) for “<bos> the cat”",
    steps: [
      { line: "if (allowed && !allowed[i]) continue;", title: "Skip suppressed tokens", note: "<pad> and <bos> are never considered.", tensors: [vrow("allowed", ALLOWED.map((a) => (a ? 1 : 0)), VOCAB, {}, 0)] },
      { line: "if (best < 0 || (logits[i] ?? -Infinity) > (logits[best] ?? -Infinity)) best = i;", title: "Keep the largest", note: "Strict > keeps the first on a tie.", tensors: [vrow("z", Z, VOCAB, { highlightColumn: GREEDY }, 2)] },
      { line: "return best;", title: "The index", note: `“${name(GREEDY)}”.`, tensors: [], values: [{ label: "token", value: String(GREEDY) }] },
    ],
  },
  interpretation: "Without suppression this model would emit <bos> forever; with it, greedy still loops on one word, which sampling and penalties address.",
  code: [{ snippet: "greedy", caption: "greedyToken (lib/inference/sampling.ts)" }],
  walkthrough: [
    { snippet: "greedy", line: "export function greedyToken(logits: Vector, allowed?: readonly boolean[]): number {", explanation: "An optional mask: callers without special tokens pass nothing." },
    { snippet: "greedy", line: "assertLogits(logits);", explanation: "Same validation as softmax." },
    { snippet: "greedy", line: "if (allowed && !allowed[i]) continue;", explanation: "Suppression without −∞ arithmetic." },
    { snippet: "greedy", line: "if (best < 0 || (logits[i] ?? -Infinity) > (logits[best] ?? -Infinity)) best = i;", explanation: "best < 0 means “nothing yet”; > (not ≥) keeps the first maximum." },
    { snippet: "greedy", line: 'if (best < 0) throw new AttentionError("fully-masked", "Every token is suppressed, so none can be chosen.");', explanation: "Refuse instead of returning −1." },
  ],
  sharedCode: [],
  concepts: [
    { name: "Sentinel values", why: "`best = −1` marks “no candidate yet”, checked after the loop." },
    { name: "Optional parameters", why: "`allowed?` keeps the common call short." },
    { name: "Monotonic transforms", why: "Softmax and ÷T preserve order, so argmax can skip them." },
  ],
  complexity: { time: "O(V).", auxiliary: "O(1).", total: "O(1) returned (one index).", note: "The cheapest decoding strategy." },
  mistakes: [
    { mistake: "Returning the max value", consequence: "A logit, not a token id." },
    { mistake: "≥ instead of >", consequence: "Ties go to the last index." },
    { mistake: "Implementing greedy as T = 0", consequence: "Division by zero." },
  ],
  related: related("greedy", "strategies", "Greedy versus sampling"),
  quiz: arrange([
    { question: "greedyToken([2, 5, 5]) returns…", options: ["1", "2", "5", "0"], answer: 0, explanation: "First maximum." },
    { question: "Does greedy need softmax?", options: ["No: softmax keeps the order", "Yes, always", "Only for ties", "Only with suppression"], answer: 0, explanation: "argmax is unchanged." },
    { question: "What happens when every token is suppressed?", options: ["fully-masked error", "returns 0", "returns −1", "returns NaN"], answer: 0, explanation: "Refused." },
    { question: "Greedy output for a fixed prompt…", options: ["never changes", "depends on the seed", "depends on T", "is random"], answer: 0, explanation: "Deterministic." },
  ]),
};

// ── 3. Temperature ───────────────────────────────────────────────────────────

const PT = (t: number) => logitsToProbabilities(applyTemperature(Z, t));
const TEMPERATURE: Content = {
  id: "temperature",
  objectives: ["Divide logits by T before softmax.", "Predict whether a temperature sharpens or flattens.", "Refuse T ≤ 0 and use greedy decoding instead."],
  concept: [
    "softmax(z / T) scales every logit difference by 1/T. Below 1 the differences grow and the top token gains (tokens tied for the top logit share it equally); above 1 they shrink towards a uniform distribution. The ranking never changes. A low temperature is still sampling, so it is not guaranteed to be deterministic.",
    "T must be a finite number above 0. T = 0 would divide by zero and a negative T would reverse the ranking; the library refuses both with `invalid-scale`, and greedy decoding is a separate strategy.",
  ],
  connection: "The Learn lesson's “Temperature” section plots probabilities against T; the lab's softmax explorer applies any of seven temperatures to logits you type.",
  formula: { caption: "Temperature", expression: "p_T = softmax(z / T),   T > 0", where: [{ symbol: "T", meaning: "temperature" }] },
  shapes: [
    ["logits", "[V]", ""],
    ["z / T", "[V]", "scaled logits"],
  ],
  diagram: { caption: "Temperature acts before softmax.", highlight: ["softmax"] },
  worked: [
    { label: "p at T = 1", working: "", result: row(PT(1)) },
    { label: "p at T = 0.5", working: "sharper", result: row(PT(0.5)) },
    { label: "p at T = 2", working: "flatter", result: row(PT(2)) },
    { label: "top probability", working: "T = 0.5 / 1 / 2", result: [0.5, 1, 2].map((t) => pct(Math.max(...PT(t)))).join(" / ") },
    { label: "T = 0", working: "", result: errorText(() => applyTemperature(Z, 0)) },
  ],
  trace: {
    snippet: "temperature",
    caption: "applyTemperature(z, 0.5), then softmax",
    steps: [
      { line: "if (!Number.isFinite(temperature) || temperature <= 0) {", title: "Check T", note: "0.5 is accepted.", tensors: [], values: [{ label: "T", value: "0.5" }] },
      { line: "const scaled = logits.map((z) => z / temperature);", title: "Scale", note: "Differences double.", tensors: [vrow("z", Z, VOCAB, {}, 2), vrow("z / 0.5", applyTemperature(Z, 0.5), VOCAB, {}, 2)] },
      { line: "assertLogits(logits);", title: "Validate", note: "Before scaling, the logits are checked like everywhere else.", tensors: [vrow("p at T = 0.5", PT(0.5))] },
    ],
  },
  interpretation: "Halving T doubles every gap between logits; probabilities follow exponentially.",
  code: [{ snippet: "temperature", caption: "applyTemperature (lib/inference/sampling.ts)" }],
  walkthrough: [
    { snippet: "temperature", line: "assertLogits(logits);", explanation: "Finite input." },
    { snippet: "temperature", line: "if (!Number.isFinite(temperature) || temperature <= 0) {", explanation: "Rejects 0, negatives, NaN and ∞ in one condition." },
    { snippet: "temperature", line: "throw new AttentionError(\"invalid-scale\"", explanation: "The message points to greedy decoding." },
    { snippet: "temperature", line: "const scaled = logits.map((z) => z / temperature);", explanation: "Pure: a new array." },
    { snippet: "temperature", line: "if (!scaled.every((z) => Number.isFinite(z))) {", explanation: "A tiny T can overflow z / T to ±∞; that is refused with a clear reason instead of producing an invalid distribution." },
    { snippet: "temperature-v1", line: "return stable(z.map((v) => v / t));", explanation: "The exercise's correct version: scale, then softmax." },
  ],
  sharedCode: [],
  concepts: [
    { name: "Guard clauses", why: "Invalid T is rejected at the top." },
    { name: "map", why: "An element-wise operation on the logits." },
    { name: "Union types for strategies", why: "Greedy has no temperature field, so T = 0 cannot be passed to it." },
  ],
  complexity: { time: "O(V).", auxiliary: "O(1) beyond the result.", total: "O(V) returned.", note: "" },
  mistakes: [
    { mistake: "z · T", consequence: "High T sharpens instead of flattening." },
    { mistake: "softmax(z) / T", consequence: "Not a distribution." },
    { mistake: "Allowing T = 0", consequence: "Division by zero." },
  ],
  related: related("temperature", "softmax", "Logits, softmax and temperature"),
  quiz: arrange([
    { question: "T = 0.5 makes the distribution…", options: ["sharper", "flatter", "uniform", "unchanged"], answer: 0, explanation: "Differences double." },
    { question: "Does temperature change the argmax?", options: ["No", "Yes", "Only for T < 1", "Only for T > 1"], answer: 0, explanation: "Order is kept." },
    { question: "What does this library do with T = 0?", options: ["Refuses it", "Uses greedy", "Returns uniform", "Returns NaN"], answer: 0, explanation: "invalid-scale." },
    { question: "As T → ∞ the distribution approaches…", options: ["uniform", "one-hot", "the logits", "zero"], answer: 0, explanation: "Differences vanish." },
  ]),
};

// ── 4. Top-k ─────────────────────────────────────────────────────────────────

const K3 = topKFilter(P, 3);
const TOP_K: Content = {
  id: "top-k",
  objectives: ["Keep the k most probable tokens with a reproducible tie rule.", "Renormalise the kept probabilities.", "Relate k = 1 and k ≥ V to greedy and to no filtering."],
  concept: [
    "`rankTokens` sorts indices by probability (descending) and by index on ties; the first k are kept. `renormalise` sets the rest to 0 and divides the kept ones by their total, so they sum to 1 again.",
    "k = 1 makes sampling identical to greedy decoding; k ≥ V keeps everything. The function first checks that its input is a probability distribution and that k is a whole number of at least 1.",
  ],
  connection: "The Learn lesson's “Top-k sampling” section shows k = 1, 3, 5; the lab's filters explorer combines top-k with top-p on the model's distribution.",
  formula: { caption: "Top-k", expression: "p′ᵢ = pᵢ / Σ_{j ∈ top-k} pⱼ for i in the top k, else 0", where: [{ symbol: "top-k", meaning: "the k most probable tokens" }] },
  shapes: [
    ["p", "[V]", "a distribution"],
    ["kept", "[V] booleans", ""],
    ["p′", "[V]", "renormalised"],
  ],
  diagram: { caption: "Filters reshape the distribution before choosing.", highlight: ["filters"] },
  worked: [
    { label: "p (special tokens suppressed)", working: "", result: row(P) },
    { label: "ranking", working: "by probability", result: RANKED.slice(0, 5).map(name).join(", ") + ", …" },
    { label: "kept (k = 3)", working: "", result: K3.kept.map((k) => (k ? "✓" : "✗")).join(" ") },
    { label: "kept mass", working: "", result: pct(P.reduce((s, p, i) => s + (K3.kept[i] ? p : 0), 0)) },
    { label: "p′", working: "divided by the kept mass", result: row(K3.probabilities) },
    { label: "k = 0", working: "", result: errorText(() => topKFilter(P, 0)) },
  ],
  trace: {
    snippet: "top-k",
    caption: "topKFilter(p, 3)",
    steps: [
      { line: "assertDistribution(probabilities);", title: "Check the input", note: "Non-negative and summing to 1.", tensors: [vrow("p", P)] },
      { line: ".filter((i) => (probabilities[i] ?? 0) > 0)", title: "The 3 most probable", note: RANKED.slice(0, 3).map(name).join(", "), tensors: [] },
      { line: "const kept = probabilities.map((_, i) => keepSet.includes(i));", title: "Flags", note: "", tensors: [vrow("kept", K3.kept.map((k) => (k ? 1 : 0)), VOCAB, {}, 0)] },
      { line: "return { kept, probabilities: renormalise(probabilities, kept) };", title: "Renormalise", note: "Sums to 1 again.", tensors: [vrow("p′", K3.probabilities)] },
    ],
  },
  interpretation: "Top-k removes the long tail regardless of how much mass it holds.",
  code: [
    { snippet: "top-k", caption: "topKFilter (lib/inference/sampling.ts)" },
    { snippet: "renormalise", caption: "renormalise" },
  ],
  walkthrough: [
    { snippet: "top-k", line: "if (!Number.isInteger(k) || k < 1)", explanation: "k is a whole number of at least 1." },
    { snippet: "top-k", line: "const keepSet = rankTokens(probabilities)", explanation: "Sorted by probability, ties by index." },
    { snippet: "top-k", line: ".filter((i) => (probabilities[i] ?? 0) > 0)", explanation: "A token with probability 0 (for example a suppressed one) is never kept, even when k is larger than the number of possible tokens." },
    { snippet: "renormalise", line: "const total = probabilities.reduce((sum, p, i) => sum + (keep[i] ? p : 0), 0);", explanation: "The kept mass." },
    { snippet: "renormalise", line: "if (!(total > 0)) throw", explanation: "`!(x > 0)` also catches NaN." },
    { snippet: "renormalise", line: "return probabilities.map((p, i) => (keep[i] ? p / total : 0));", explanation: "Filtered tokens become exactly 0." },
  ],
  sharedCode: [{ snippet: "assert-distribution", caption: "assertDistribution" }],
  concepts: [
    { name: "Comparator with tie-break", why: "`p[b] − p[a] || a − b` gives one deterministic order." },
    { name: "includes", why: "Membership in a short list; no Set needed for V = 12." },
    { name: "Composition", why: "Every filter ends with the same `renormalise`." },
  ],
  complexity: { time: "O(V log V) for the sort (+ O(V·k) for includes).", auxiliary: "O(V) for the sorted indices.", total: "O(V) returned.", note: "Real implementations use a partial selection, O(V)." },
  mistakes: [
    { mistake: "No renormalisation", consequence: "Probabilities sum to less than 1." },
    { mistake: "Keeping the first k indices", consequence: "Vocabulary order instead of probability." },
    { mistake: "No tie rule", consequence: "Results depend on the sort's stability." },
  ],
  related: related("top-k", "filters", "Top-k and top-p"),
  quiz: arrange([
    { question: "k = 1 is equivalent to…", options: ["greedy decoding", "no filtering", "T = 0.5", "top-p = 1"], answer: 0, explanation: "One token survives." },
    { question: "After filtering, the kept probabilities…", options: ["are renormalised to sum to 1", "keep their old values", "become uniform", "become logits"], answer: 0, explanation: "Divided by the kept mass." },
    { question: "Ties at the boundary go to…", options: ["the lower index", "the higher index", "a random token", "both"], answer: 0, explanation: "Reproducible." },
    { question: "k = 20 with V = 12…", options: ["keeps all 12", "is refused", "keeps 0", "keeps 8"], answer: 0, explanation: "slice stops at V." },
  ]),
};

// ── 5. Top-p ─────────────────────────────────────────────────────────────────

const NUC = topPFilter(P, 0.75);
const TOP_P: Content = {
  id: "top-p",
  objectives: ["Keep the smallest high-probability set whose mass reaches p.", "Include the token that crosses p.", "Explain why top-p adapts to the distribution's shape."],
  concept: [
    "Walk tokens from most to least probable, adding probabilities. Before each token, if the mass already reaches p, stop; otherwise keep the token — even if it pushes the total past p. That last token is the one that crosses p, and keeping it guarantees the kept mass is at least p and at least one token survives.",
    "A small tolerance (10⁻⁹) absorbs rounding, so p = 1 keeps every token even if the sum is 0.9999999999. Then `renormalise` rescales the nucleus.",
  ],
  connection: "The Learn lesson's “Top-p (nucleus) sampling” section draws the cumulative sums; the lab's filters explorer lets you type p and see which token crosses it.",
  formula: { caption: "Top-p", expression: "keep the shortest prefix of the sorted tokens with Σ p ≥ p_threshold", where: [{ symbol: "p_threshold", meaning: "in (0, 1]" }] },
  shapes: [
    ["p", "[V]", "a distribution"],
    ["kept, mass", "[V], number", "the nucleus and its mass"],
  ],
  diagram: { caption: "Top-p is the second filter.", highlight: ["filters"] },
  worked: [
    { label: "sorted p", working: "largest first", result: RANKED.slice(0, 5).map((i) => `${name(i)} ${pct(P[i] ?? 0)}`).join(", ") },
    { label: "kept (p = 0.75)", working: "until the mass reaches 0.75", result: RANKED.filter((i) => NUC.kept[i]).map(name).join(", ") },
    { label: "mass", working: "≥ 0.75", result: num(NUC.mass) },
    { label: "p′", working: "renormalised", result: row(NUC.probabilities) },
    { label: "[0.5, 0.3, 0.15, 0.05], p = 0.6", working: "0.3 crosses 0.6", result: topPFilter([0.5, 0.3, 0.15, 0.05], 0.6).kept.map((k) => (k ? "✓" : "✗")).join(" ") },
    { label: "p = 1.5", working: "", result: errorText(() => topPFilter(P, 1.5)) },
  ],
  trace: {
    snippet: "top-p",
    caption: "topPFilter(p, 0.75)",
    steps: [
      { line: "for (const index of rankTokens(probabilities)) {", title: "Sorted order", note: RANKED.slice(0, 4).map(name).join(" → "), tensors: [vrow("p", P)] },
      { line: "kept[index] = true;", title: "Keep it", note: "Every visited token is kept, including the one that crosses p.", tensors: [vrow("kept", NUC.kept.map((k) => (k ? 1 : 0)), VOCAB, {}, 0)] },
      { line: "if (mass >= p - PROBABILITY_TOLERANCE) break;", title: "Reached p?", note: "Checked AFTER adding the token, so at least one token is always kept.", tensors: [] },
      { line: "return { kept, probabilities: renormalise(probabilities, kept), mass };", title: "Renormalise", note: `Divided by ${num(NUC.mass)}.`, tensors: [vrow("p′", NUC.probabilities)] },
    ],
  },
  interpretation: "When the model is confident, a few tokens reach p; when it is not, many do: the nucleus adapts.",
  code: [{ snippet: "top-p", caption: "topPFilter (lib/inference/sampling.ts)" }],
  walkthrough: [
    { snippet: "top-p", line: "if (!Number.isFinite(p) || p <= 0 || p > 1)", explanation: "p is in (0, 1]." },
    { snippet: "top-p", line: "const kept = probabilities.map(() => false);", explanation: "Start with nothing kept." },
    { snippet: "top-p", line: "if (probability === 0) break;", explanation: "Sorted order: once a probability is 0, every later one is too; such tokens can never be drawn." },
    { snippet: "top-p", line: "mass += probability;", explanation: "Running total in sorted order." },
    { snippet: "top-p", line: "if (mass >= p - PROBABILITY_TOLERANCE) break;", explanation: "Keep first, then test: the crossing token is kept and, for any p > 0, at least one token survives." },
    { snippet: "top-p", line: "return { kept, probabilities: renormalise(probabilities, kept), mass };", explanation: "The mass is returned for display and tests." },
  ],
  sharedCode: [{ snippet: "renormalise", caption: "renormalise" }],
  concepts: [
    { name: "Loop order matters", why: "Keep-then-test includes the crossing token and never keeps nothing; testing first would keep nothing when p is below the tolerance." },
    { name: "Floating-point tolerance", why: "Sums of doubles rarely hit p exactly." },
    { name: "for … of with break", why: "Stops as soon as the nucleus is complete." },
  ],
  complexity: { time: "O(V log V) for sorting.", auxiliary: "O(V).", total: "O(V) returned.", note: "" },
  mistakes: [
    { mistake: "Excluding the crossing token", consequence: "The kept mass can be below p; tiny p keeps nothing." },
    { mistake: "Not sorting", consequence: "Vocabulary order decides the nucleus." },
    { mistake: "No tolerance", consequence: "p = 1 might drop a token." },
  ],
  related: related("top-p", "filters", "Top-k and top-p"),
  quiz: arrange([
    { question: "Sorted [0.5, 0.3, 0.15, 0.05], p = 0.6: how many kept?", options: ["2", "1", "3", "4"], answer: 0, explanation: "0.3 crosses 0.6." },
    { question: "Is the crossing token kept?", options: ["Yes", "No", "Only if p < 0.5", "Only with top-k"], answer: 0, explanation: "By definition." },
    { question: "p = 1 keeps…", options: ["every token", "one token", "none", "half"], answer: 0, explanation: "The whole mass." },
    { question: "Top-p differs from top-k because it…", options: ["adapts to the distribution's shape", "uses temperature", "is deterministic", "needs no sort"], answer: 0, explanation: "A variable count." },
  ]),
};

// ── 6. Sampling ──────────────────────────────────────────────────────────────

const RANDOM = seededRandom(3);
const US = [RANDOM(), RANDOM(), RANDOM()];
const CUM = P.reduce<number[]>((acc, p) => [...acc, (acc[acc.length - 1] ?? 0) + p], []);
const SAMPLING: Content = {
  id: "sampling",
  objectives: ["Draw a token with probability pᵢ from one uniform number.", "Make draws reproducible with a seed.", "Never draw a zero-probability token."],
  concept: [
    "Lay the probabilities end to end on [0, 1): token i owns an interval of length pᵢ. A uniform u falls in token i's interval with probability pᵢ. `sampleIndex` walks the running total and returns the first token whose total exceeds u; zero-probability tokens own empty intervals and are skipped.",
    "`seededRandom(seed)` (mulberry32) returns the same sequence of u values for the same seed, so a sampled generation can be repeated exactly in tests, lessons and the lab.",
  ],
  connection: "The Learn lesson's “Drawing a token, reproducibly” section shows u against the running total; the lab's strategies explorer prints every u of a run.",
  formula: { caption: "Inverse-CDF sampling", expression: "token = min { i : Σ_{j ≤ i} pⱼ > u },   u ~ U[0, 1)", where: [{ symbol: "u", meaning: "from a seeded generator" }] },
  shapes: [
    ["p", "[V]", "a distribution"],
    ["u", "number in [0, 1)", ""],
    ["result", "1 index", ""],
  ],
  diagram: { caption: "Sampling chooses a token from the filtered distribution.", highlight: ["choose"] },
  worked: [
    { label: "running totals", working: "in vocabulary order", result: row(CUM) },
    { label: "seed 3: u₁, u₂, u₃", working: "mulberry32", result: row(US) },
    { label: "draws", working: "first total above u", result: US.map((u) => name(sampleIndex(P, u))).join(", ") },
    { label: "[0.5, 0, 0.5], u = 0.5", working: "skips the empty interval", result: String(sampleIndex([0.5, 0, 0.5], 0.5)) },
    { label: "u = 1", working: "", result: errorText(() => sampleIndex(P, 1)) },
  ],
  trace: {
    snippet: "sample-index",
    caption: `sampleIndex(p, ${US[0]?.toFixed(3) ?? ""})`,
    steps: [
      { line: "if (!Number.isFinite(u) || u < 0 || u >= 1)", title: "Check u", note: "[0, 1).", tensors: [], values: [{ label: "u", value: num(US[0] ?? 0) }] },
      { line: "if (p === 0) continue;", title: "Skip zero-probability tokens", note: "<pad> and <bos> are skipped.", tensors: [vrow("p", P)] },
      { line: "cumulative += p;", title: "Running total", note: "", tensors: [vrow("Σ", CUM)] },
      { line: "if (u < cumulative) return i;", title: "First total above u", note: `“${name(sampleIndex(P, US[0] ?? 0))}”.`, tensors: [] },
    ],
  },
  interpretation: "Each token's chance equals its probability, and the seed makes the whole run reproducible.",
  code: [
    { snippet: "sample-index", caption: "sampleIndex (lib/inference/sampling.ts)" },
    { snippet: "seeded-random", caption: "seededRandom (lib/transformer/random.ts)" },
  ],
  walkthrough: [
    { snippet: "sample-index", line: "assertDistribution(probabilities);", explanation: "Must be a distribution." },
    { snippet: "sample-index", line: "if (u < cumulative) return i;", explanation: "Strict <: a boundary belongs to the next interval." },
    { snippet: "sample-index", line: "return last;", explanation: "Guards u just below 1 when rounding leaves the total a hair under 1." },
    { snippet: "seeded-random", line: "let state = Math.trunc(seed) >>> 0;", explanation: "A 32-bit unsigned state." },
    { snippet: "seeded-random", line: "return ((t ^ (t >>> 14)) >>> 0) / 4294967296;", explanation: "Divide by 2³² for [0, 1)." },
  ],
  sharedCode: [],
  concepts: [
    { name: "Closures with state", why: "`seededRandom` returns a function that updates its own `state`." },
    { name: "Bitwise operations", why: "`>>> 0` and `Math.imul` keep 32-bit integer arithmetic." },
    { name: "Dependency injection", why: "Tests pass a fixed u; the loop passes the generator." },
  ],
  complexity: { time: "O(V) per draw.", auxiliary: "O(1).", total: "O(1) returned.", note: "Binary search over a prefix sum gives O(log V) for many draws." },
  mistakes: [
    { mistake: "u ≤ total", consequence: "Boundaries go to the earlier token." },
    { mistake: "Comparing u with each pᵢ", consequence: "Wrong frequencies." },
    { mistake: "Math.random()", consequence: "Runs cannot be reproduced." },
  ],
  related: related("seeded-sampling", "strategies", "Greedy versus sampling"),
  quiz: arrange([
    { question: "[0.2, 0.3, 0.5], u = 0.4 draws…", options: ["token 1", "token 0", "token 2", "none"], answer: 0, explanation: "Totals 0.2, 0.5." },
    { question: "A token with probability 0 is drawn…", options: ["never", "sometimes", "when u = 0", "when u ≈ 1"], answer: 0, explanation: "Empty interval." },
    { question: "The same seed gives…", options: ["the same draws", "different draws", "uniform draws", "greedy output"], answer: 0, explanation: "Deterministic generator." },
    { question: "u is drawn from…", options: ["[0, 1)", "[0, 1]", "(−1, 1)", "the logits"], answer: 0, explanation: "Half-open." },
  ]),
};

// ── 7. Repetition penalty ────────────────────────────────────────────────────

const HISTORY = ids(["<bos>", "the", "cat", "ran"]);
const PEN = applyRepetitionPenalty(Z, HISTORY, 2);
const PENALTY: Content = {
  id: "repetition-penalty",
  objectives: ["Implement the CTRL repetition penalty with its sign convention.", "Penalise each seen token once.", "Explain the effect on probabilities."],
  concept: [
    "For every token already in the context, a positive logit is divided by θ and a negative logit is multiplied by θ. Both make the token less likely when θ > 1; dividing a negative logit would do the opposite. θ = 1 is off.",
    "The penalty is applied once per distinct token, however many times it appeared (as in Hugging Face's RepetitionPenaltyLogitsProcessor). Ids are validated against the vocabulary size.",
  ],
  connection: "The Learn lesson's “Repetition penalty” section compares greedy runs with and without it; the lab's penalty explorer lets you mark seen tokens and pick θ.",
  formula: { caption: "CTRL repetition penalty", expression: "z′ᵢ = zᵢ / θ if zᵢ > 0 else zᵢ · θ   (i in history)", where: [{ symbol: "θ", meaning: "> 0; 1 = off" }] },
  shapes: [
    ["logits", "[V]", ""],
    ["history", "[t] ids", "the context so far"],
  ],
  diagram: { caption: "The penalty acts on logits, before softmax.", highlight: ["penalty"] },
  worked: [
    { label: "history", working: "“<bos> the cat ran”", result: row(HISTORY) },
    { label: "logits", working: "", result: row(Z) },
    { label: "penalised, θ = 2", working: "seen tokens move down", result: row(PEN) },
    { label: "p(“ran”) before / after", working: "", result: `${pct(P[ids(["ran"])[0] ?? 0] ?? 0)} / ${pct(allowedProbabilities(PEN, ALLOWED)[ids(["ran"])[0] ?? 0] ?? 0)}` },
    { label: "θ = 0", working: "", result: errorText(() => applyRepetitionPenalty(Z, HISTORY, 0)) },
  ],
  trace: {
    snippet: "repetition-penalty",
    caption: "applyRepetitionPenalty(z, “<bos> the cat ran”, 2)",
    steps: [
      { line: "if (!Number.isFinite(penalty) || penalty <= 0)", title: "Check θ", note: "2 is accepted.", tensors: [] },
      { line: "for (const id of history) {", title: "Check every id", note: "All four are in the vocabulary.", tensors: [], values: [{ label: "history", value: words(HISTORY).join(" ") }] },
      { line: "return logits.map((z, i) => (history.includes(i) ? (z > 0 ? z / penalty : z * penalty) : z));", title: "Penalise seen tokens", note: "Unseen ones are unchanged.", tensors: [vrow("z", Z, VOCAB, {}, 2), vrow("z′", PEN, VOCAB, {}, 2)] },
    ],
  },
  interpretation: "Both positive and negative logits move down; a seen token always loses probability.",
  code: [{ snippet: "repetition-penalty", caption: "applyRepetitionPenalty (lib/inference/sampling.ts)" }],
  walkthrough: [
    { snippet: "repetition-penalty", line: "assertLogits(logits);", explanation: "Finite logits." },
    { snippet: "repetition-penalty", line: "if (!Number.isFinite(penalty) || penalty <= 0)", explanation: "θ ≤ 0 would flip signs or divide by zero." },
    { snippet: "repetition-penalty", line: "if (!Number.isInteger(id) || id < 0 || id >= logits.length)", explanation: "Every history id must be a vocabulary index." },
    { snippet: "repetition-penalty", line: "return logits.map((z, i) => (history.includes(i) ? (z > 0 ? z / penalty : z * penalty) : z));", explanation: "includes makes it once per token: duplicates do not compound." },
    { snippet: "penalty-v2", line: "return z.map((v, i) => (history.includes(i) ? (v > 0 ? v / theta : v * theta) : v));", explanation: "The exercise's correct version has the same shape." },
  ],
  sharedCode: [],
  concepts: [
    { name: "Nested conditional expressions", why: "Seen? Then the sign decides ÷ or ×." },
    { name: "Mapping over the vocabulary", why: "Iterating logits, not history, gives once-per-token automatically." },
    { name: "Validation of ids", why: "An out-of-range id would silently do nothing." },
  ],
  complexity: { time: "O(V · t) with includes (O(V + t) with a lookup table).", auxiliary: "O(1) beyond the result.", total: "O(V) returned.", note: "" },
  mistakes: [
    { mistake: "Dividing negative logits", consequence: "The repeated token becomes MORE likely." },
    { mistake: "Penalising per occurrence", consequence: "θ^k for a token seen k times." },
    { mistake: "θ < 1", consequence: "Encourages repetition." },
  ],
  related: related("repetition-penalty", "penalty", "Repetition penalty"),
  quiz: arrange([
    { question: "θ = 2, seen logit −3 becomes…", options: ["−6", "−1.5", "3", "−3"], answer: 0, explanation: "× θ." },
    { question: "θ = 2, seen logit 3 becomes…", options: ["1.5", "6", "−3", "3"], answer: 0, explanation: "÷ θ." },
    { question: "A token seen three times is penalised…", options: ["once", "three times", "never", "θ³"], answer: 0, explanation: "Per token." },
    { question: "θ = 1 means…", options: ["no penalty", "maximum penalty", "greedy", "refused"], answer: 0, explanation: "Identity." },
  ]),
};

// ── 8. Generation loop ───────────────────────────────────────────────────────

const RUN = generate(PROMPT, MODEL, { decoding: decoding({ kind: "sample", temperature: 2 }), maxNewTokens: 8, seed: 3, cache: false, eosToken: EOS });
const LOOP: Content = {
  id: "generation-loop",
  objectives: ["Write the autoregressive loop: logits → choice → append → repeat.", "Stop at EOS, the token budget or the context limit.", "Run it with and without a cache and get the same tokens."],
  concept: [
    "`generate` validates the prompt and budget, seeds a generator, and loops: get the last position's logits, call `chooseNextToken` (penalty, suppression, greedy or temperature → top-k → top-p → draw), record the step, append the token. A stop reason is computed after each step: EOS chosen, budget reached, or context full.",
    "With `cache: true` the prompt is prefilled once and each later step calls `decodeStep` with only the new token; with `cache: false` the whole sequence is re-run every step. The two produce the same tokens.",
  ],
  connection: "The Learn lesson's “The autoregressive generation loop” and “Stopping” sections; the lab's loop explorer steps through each choice.",
  formula: { caption: "Autoregressive generation", expression: "y_{t+1} = choose(logits(y_1 … y_t)),  until y = <eos> or budget or context", where: [{ symbol: "choose", meaning: "greedy or sampling" }] },
  shapes: [
    ["prompt", "[n] ids", ""],
    ["generated", "[≤ max] ids", "including EOS if chosen"],
    ["steps", "one record per token", "context, choice, cache size"],
  ],
  diagram: { caption: "The loop ties every stage together.", highlight: ["logits", "penalty", "softmax", "filters", "choose", "loop"] },
  worked: [
    { label: "prompt", working: "", result: words(RUN.prompt).join(" ") },
    { label: "strategy", working: "sample, T = 2, seed 3", result: "suppress <pad>, <bos>" },
    { label: "u values", working: "", result: RUN.steps.map((s) => (s.choice.u ?? 0).toFixed(3)).join(", ") },
    { label: "generated", working: "", result: words(RUN.generated).join(" ") },
    { label: "stop reason", working: "", result: RUN.stopReason },
    { label: "empty prompt", working: "", result: errorText(() => generate([], MODEL, { decoding: decoding({ kind: "greedy" }), maxNewTokens: 3, seed: 0, cache: true })) },
  ],
  trace: {
    snippet: "generate",
    caption: "generate(<bos> the cat, T = 2, seed 3, EOS)",
    steps: [
      { line: "const random = seededRandom(options.seed);", title: "Seed the draws", note: "Seed 3.", tensors: [] },
      { line: "if (!options.cache) logits = decoderOnlyForward(tokens, model).logits[tokens.length - 1] ?? [];", title: "Logits of the last position", note: "Uncached: the whole sequence is re-run.", tensors: [vrow("logits", RUN.steps[0]?.choice.logits ?? [], VOCAB, {}, 2)] },
      { line: "const choice = chooseNextToken(logits, tokens, options.decoding, random);", title: "Choose", note: `u = ${(RUN.steps[0]?.choice.u ?? 0).toFixed(3)} → “${name(RUN.steps[0]?.choice.token ?? 0)}”.`, tensors: [vrow("final p", RUN.steps[0]?.choice.final ?? [])] },
      { line: "tokens.push(choice.token);", title: "Append and feed back", note: "The next step sees one more token.", tensors: [], values: [{ label: "tokens", value: words([...RUN.prompt, RUN.generated[0] ?? 0]).join(" ") }] },
      { line: 'const stopReason: StopReason | null = choice.token === options.eosToken ? "eos"', title: "Stop?", note: `Finally: ${RUN.stopReason}, after ${RUN.generated.length} tokens.`, tensors: [] },
    ],
  },
  interpretation: "Every step depends on the previous choice, which is why decoding is sequential and why caching the past pays off.",
  code: [
    { snippet: "generate", caption: "generate (lib/inference/generate.ts)" },
    { snippet: "choose-next-token", caption: "chooseNextToken (lib/inference/sampling.ts)" },
  ],
  walkthrough: [
    { snippet: "generate", line: "if (prompt.length >= MAX_CONTEXT) throw", explanation: "No room left to generate." },
    { snippet: "generate", line: "const first = prefill(tokens, model);", explanation: "Cached path: one parallel pass over the prompt." },
    { snippet: "generate", line: "const choice = chooseNextToken(logits, tokens, options.decoding, random);", explanation: "The whole history is passed, for the penalty." },
    { snippet: "choose-next-token", line: "const allowed = suppressionMask(penalised.length, options.suppressTokens ?? []);", explanation: "Suppression as a validated mask: unknown ids and a fully suppressed vocabulary are refused." },
    { snippet: "choose-next-token", line: "let final = allowedProbabilities(scaled, allowed);", explanation: "Softmax over the allowed tokens only, in logit space, so suppression cannot underflow the rest to 0." },
    { snippet: "choose-next-token", line: "if (strategy.topK !== undefined) ({ kept: topK, probabilities: final } = topKFilter(final, strategy.topK));", explanation: "Destructuring assignment to existing variables needs parentheses; each stage keeps its own flags." },
    { snippet: "choose-next-token", line: "const kept = allowed.map((ok, i) => ok && (topK?.[i] ?? true) && (topP?.[i] ?? true));", explanation: "kept = allowed AND inside every filter that ran." },
    { snippet: "generate", line: "const next = decodeStep(choice.token, cache, model);", explanation: "Cached path: only the new token is processed." },
  ],
  sharedCode: [],
  concepts: [
    { name: "for (;;) with return", why: "Several stop conditions, one explicit exit." },
    { name: "Records per step", why: "Tests and the lab inspect every choice." },
    { name: "Strategy objects", why: "`options.decoding` bundles strategy, penalty and suppression." },
  ],
  complexity: { time: "Uncached: Σ over steps of a full forward pass, O(N · L · (t² d + t d²)). Cached: one prefill + N one-token steps, O(N · L · (t d + d²)).", auxiliary: "O(t · V) for the recorded choices; O(L · t · d) for the cache.", total: "Plus O(N) generated ids.", note: "Decoding functions are O(V log V) per step, negligible next to the model." },
  mistakes: [
    { mistake: "Not appending the token", consequence: "Every step sees the same input." },
    { mistake: "≤ in the budget check", consequence: "One token too many." },
    { mistake: "No context limit", consequence: "Positions past the model's maximum." },
  ],
  related: related("autoregressive-loop", "loop", "The generation loop"),
  quiz: arrange([
    { question: "Which logits does each step use?", options: ["The last position's", "The first position's", "All positions averaged", "The prompt's"], answer: 0, explanation: "Next token only." },
    { question: "EOS chosen at step 3 with a budget of 8: how many tokens?", options: ["3", "8", "2", "4"], answer: 0, explanation: "EOS is kept." },
    { question: "Cached and uncached loops produce…", options: ["the same tokens", "different tokens", "different lengths", "different seeds"], answer: 0, explanation: "Same numbers." },
    { question: "Why is the history passed to chooseNextToken?", options: ["For the repetition penalty", "For the softmax", "For the seed", "For top-k"], answer: 0, explanation: "Seen tokens." },
  ]),
};

// ── 9. KV cache ──────────────────────────────────────────────────────────────

const PRE = prefill(PROMPT, MODEL);
const KV_CACHE: Content = {
  id: "kv-cache",
  objectives: ["Create an empty cache and append rows immutably.", "Fill a cache from one forward pass (prefill).", "State what is stored: per layer, one key row and one value row per position."],
  concept: [
    "A layer's cache holds K and V packed across heads, [t × h·d_k]. `createKvCache` makes empty layers; `appendToCache` returns a new cache with one row added to one layer, sharing the old rows. Old caches stay valid, so every step can be inspected.",
    "`prefill` runs the ordinary causal forward pass over the prompt once and copies each block's projected K and V into the cache. Those are exactly the rows a later step needs, because later tokens never change earlier positions in a causal model.",
  ],
  connection: "The Learn lesson's “The KV cache” section draws prefill and decode; the lab's cache explorer shows the stored keys growing.",
  formula: { caption: "What a cache stores", expression: "cache[l] = (K_l [t × h·d_k], V_l [t × h·d_v]) for every layer l", where: [{ symbol: "t", meaning: "positions processed so far" }] },
  shapes: [
    ["cache", "L × ([t × h·d_k], [t × h·d_v])", "here 2 × ([t × 8], [t × 8])"],
    ["prefill", "prompt [n] → cache with t = n", ""],
  ],
  diagram: { caption: "The cache feeds every decode step.", highlight: ["cache"] },
  worked: [
    { label: "createKvCache(2)", working: "", result: `${createKvCache(2).layers.length} layers, ${cacheLength(createKvCache(2))} positions` },
    { label: "append one row", working: "layer 0", result: `layer 0: ${appendToCache(createKvCache(2), 0, [1, 2], [3, 4]).layers[0]?.keys.length} row; layer 1: ${appendToCache(createKvCache(2), 0, [1, 2], [3, 4]).layers[1]?.keys.length} rows` },
    { label: "prefill(<bos> the cat)", working: "", result: `${cacheLength(PRE.cache)} positions per layer` },
    { label: "layer 1 K, last row", working: "“cat”", result: row(PRE.cache.layers[0]?.keys[2] ?? []) },
    { label: "width mismatch", working: "", result: errorText(() => appendToCache(appendToCache(createKvCache(1), 0, [1, 2], [1, 2]), 0, [1], [1])) },
  ],
  trace: {
    snippet: "prefill",
    caption: "prefill(<bos> the cat, MODEL)",
    steps: [
      { line: "const run = decoderOnlyForward(prompt, model);", title: "One forward pass", note: "All three positions in parallel.", tensors: [] },
      { line: "const cache: KvCache = { layers: run.blocks.map((b) => ({ keys: b.attention.projected.key, values: b.attention.projected.value })) };", title: "Copy K and V", note: "Layer 1 keys:", tensors: [tt("K (layer 1)", PRE.cache.layers[0]?.keys ?? [], words(PROMPT), Array.from({ length: 8 }, (_, i) => `d${i}`), { groupWidth: 4 })] },
      { line: "return { cache, logits: run.logits };", title: "Logits too", note: "The last row gives the first generated token.", tensors: [vrow("last logits", PRE.logits[2] ?? [], VOCAB, {}, 2)] },
    ],
  },
  interpretation: "Prefill is parallel; everything after it is one position at a time.",
  code: [
    { snippet: "kv-cache-types", caption: "LayerCache, KvCache" },
    { snippet: "create-cache", caption: "createKvCache, cacheLength" },
    { snippet: "append-to-cache", caption: "appendToCache" },
    { snippet: "prefill", caption: "prefill" },
  ],
  walkthrough: [
    { snippet: "create-cache", line: "return { layers: Array.from({ length: layers }, () => ({ keys: [], values: [] })) };", explanation: "One independent pair of arrays per layer." },
    { snippet: "append-to-cache", line: "if (key.length !== width", explanation: "Every row has the same width." },
    { snippet: "append-to-cache", line: "const updated: LayerCache = { keys: [...current.keys, key], values: [...current.values, value] };", explanation: "New arrays; the rows themselves are shared, not copied." },
    { snippet: "append-to-cache", line: "return { layers: cache.layers.map((l, i) => (i === layer ? updated : l)) };", explanation: "Only one layer changes." },
    { snippet: "prefill", line: "const run = decoderOnlyForward(prompt, model);", explanation: "Module 07's forward pass, unchanged." },
  ],
  sharedCode: [],
  concepts: [
    { name: "Structural sharing", why: "A new outer array, old inner rows: cheap and safe." },
    { name: "readonly types", why: "`readonly (readonly number[])[]` prevents accidental mutation." },
    { name: "Reusing results", why: "`projected.key` from multiHeadAttention is exactly what the cache needs." },
  ],
  complexity: { time: "append: O(t) to copy row references; prefill: one forward pass.", auxiliary: "O(t) per append (new outer arrays).", total: "Cache memory O(L · t · h · d_k) — the quantity serving systems must budget.", note: "Real caches preallocate and write in place." },
  mistakes: [
    { mistake: "Pushing into the old arrays", consequence: "Earlier caches change too." },
    { mistake: "Replacing instead of appending", consequence: "The context is lost." },
    { mistake: "Caching queries", consequence: "Queries are never reused; only K and V are." },
  ],
  related: related("kv-cache", "cache", "KV cache"),
  quiz: arrange([
    { question: "What does a KV cache store?", options: ["Keys and values of past positions", "Queries", "Logits", "Weights"], answer: 0, explanation: "K and V." },
    { question: "After prefilling 5 tokens, each layer holds…", options: ["5 rows", "1 row", "0 rows", "25 rows"], answer: 0, explanation: "One per position." },
    { question: "Why may K and V of earlier positions be reused?", options: ["Causal attention: later tokens never change them", "They are constants", "They are trained", "They are zero"], answer: 0, explanation: "Causal isolation." },
    { question: "appendToCache leaves the old cache…", options: ["unchanged", "emptied", "doubled", "sorted"], answer: 0, explanation: "Immutable update." },
  ]),
};

// ── 10. Cached attention ─────────────────────────────────────────────────────

const SAT = ids(["sat"])[0] ?? 0;
const STEP = decodeStep(SAT, PRE.cache, MODEL);
const FULL = decoderOnlyForward([...PROMPT, SAT], MODEL).logits[3] ?? [];
const SEQ4 = words([...PROMPT, SAT]);
const CACHED: Content = {
  id: "cached-attention",
  objectives: ["Process one new token against the cache, layer by layer.", "Show that the new query attends to every cached position.", "Verify cached logits equal a full recompute."],
  concept: [
    "`decodeStep` embeds the new token at position t (the cache length), and for each layer computes q, k, v for that one row, appends k and v, splits heads, and runs scaled dot-product attention of the single query against all t + 1 cached keys. No mask is needed: every cached position is in the past. The rest of the block (W_O, residuals, norms, FFN) runs on one row.",
    "The result equals the full forward pass at that position up to rounding; the tests require agreement within 10⁻¹⁰ for Pre-LN and Post-LN models. What is saved is recomputing the prefix; attention over the whole context remains.",
  ],
  connection: "The Learn lesson's “Cached attention still reads the whole context” section; the lab's cache explorer compares cached and uncached logits at every step.",
  formula: { caption: "One cached step (one head)", expression: "a = softmax(q · K_cacheᵀ / √d_k) · V_cache     q [1 × d_k], K_cache [t × d_k]", where: [{ symbol: "K_cache", meaning: "including the new row" }] },
  shapes: [
    ["new token", "1 id → [1 × d]", ""],
    ["weights", "[1 × t] per head", "all cached positions"],
    ["logits", "[V]", "the next token's scores"],
  ],
  diagram: { caption: "Decode steps reuse the cache.", highlight: ["cache", "logits"] },
  worked: [
    { label: "new token", working: "position 3", result: "sat" },
    { label: "layer 1, head 1 weights", working: "[1 × 4]", result: row(STEP.layers[0]?.heads[0]?.weights[0] ?? []) },
    { label: "cached logits", working: "", result: row(STEP.logits) },
    { label: "full forward logits", working: "decoderOnlyForward(…)[3]", result: row(FULL) },
    { label: "max difference", working: "", result: Math.max(...STEP.logits.map((v, i) => Math.abs(v - (FULL[i] ?? 0)))).toExponential(1) },
    { label: "wrong cache", working: "5 layers for a 2-layer model", result: errorText(() => decodeStep(SAT, createKvCache(5), MODEL)) },
  ],
  trace: {
    snippet: "decode-step",
    caption: "decodeStep(“sat”, cache of 3, MODEL)",
    steps: [
      { line: "const position = cacheLength(cache);", title: "Position = cache length", note: "3.", tensors: [], values: [{ label: "position", value: "3" }] },
      { line: "grown = appendToCache(grown, l, key, value);", title: "Append k, v", note: "Layer 1 now holds 4 keys.", tensors: [tt("K (layer 1)", STEP.cache.layers[0]?.keys ?? [], SEQ4, Array.from({ length: 8 }, (_, i) => `d${i}`), { groupWidth: 4, highlightRow: 3 })] },
      { line: "const results = qs.map((q, h) => scaledDotProductAttention(q, ks[h] ?? [], vs[h] ?? []));", title: "Attend to every position", note: "One query, four keys.", tensors: [tt("weights (head 1)", STEP.layers[0]?.heads[0]?.weights ?? [], ["sat₃"], SEQ4)] },
      { line: "return { logits: vocabularyProjection(final, model)[0] ?? [], cache: grown, layers };", title: "Logits", note: "Equal to the full forward pass.", tensors: [vrow("cached", STEP.logits, VOCAB, {}, 2), vrow("full", FULL, VOCAB, {}, 2)] },
    ],
  },
  interpretation: "The weights row has one entry per cached position: the cache does not shorten attention, it only avoids recomputing the past.",
  code: [{ snippet: "decode-step", caption: "decodeStep (lib/inference/kv-cache.ts)" }],
  walkthrough: [
    { snippet: "decode-step", line: "const pe = createSinusoidalEncoding(position, d);", explanation: "The new token's position vector, computed for one position." },
    { snippet: "decode-step", line: "const query = linearProjection(attentionInput, weights.wq, weights.bq)[0] ?? [];", explanation: "Only one row is projected." },
    { snippet: "decode-step", line: "const ks = splitHeads(layerCache.keys, heads);", explanation: "All cached keys, split per head." },
    { snippet: "decode-step", line: "const results = qs.map((q, h) => scaledDotProductAttention(q, ks[h] ?? [], vs[h] ?? []));", explanation: "No mask: everything cached is in the past." },
    { snippet: "decode-step", line: "const attended = linearProjection(concatenateHeads(results.map((r) => r.output)), weights.wo, weights.bo);", explanation: "Same W_O as the full pass." },
  ],
  sharedCode: [],
  concepts: [
    { name: "forEach with an index", why: "`model.decoderOnly.forEach((params, l) => …)` pairs each block with its cache layer." },
    { name: "Reassigning a local", why: "`grown` and `x` carry the state from layer to layer." },
    { name: "Equivalence tests", why: "Cached = uncached within 1e-10 is the property that matters." },
  ],
  complexity: { time: "Per step: O(L · (d² + d · d_ff + t · d)) + O(d · V).", auxiliary: "O(L · t) new row references in the grown cache.", total: "O(V) logits plus the grown cache.", note: "Uncached: O(L · (t · d² + t · d · d_ff + t² · d)) per step." },
  mistakes: [
    { mistake: "Attending only to the new key", consequence: "No context." },
    { mistake: "Wrong position for the new token", consequence: "Positional encodings shift; results differ." },
    { mistake: "Forgetting the scale", consequence: "Cached ≠ uncached." },
  ],
  related: related("cached-attention", "cache", "KV cache"),
  quiz: arrange([
    { question: "With 7 cached positions the new query's weights are…", options: ["[1 × 7]", "[7 × 7]", "[1 × 1]", "[7 × 1]"], answer: 0, explanation: "One query, seven keys." },
    { question: "Why is no mask needed in a cached step?", options: ["Every cached position is in the past", "Masks are slow", "There is one head", "Softmax masks itself"], answer: 0, explanation: "Causality is built in." },
    { question: "Cached and uncached logits differ by…", options: ["rounding only", "a lot", "the temperature", "one token"], answer: 0, explanation: "≤ 1e-10." },
    { question: "The new token's position equals…", options: ["the cache length", "0", "the vocabulary size", "the layer index"], answer: 0, explanation: "Next free position." },
  ]),
};

// ── 11. Cost ─────────────────────────────────────────────────────────────────

const TINY = { dModel: 8, dFf: 16, layers: 2, vocabSize: 12 };
const L7 = kvCacheBytes({ layers: 32, kvHeads: 32, headDim: 128, tokens: 4096 });
const COST: Content = {
  id: "cost",
  objectives: ["Compute KV-cache memory from a model's shape.", "Count multiplications for a cached and an uncached decoding step.", "Show that the cached step's attention term still grows with the context."],
  concept: [
    "Cache bytes = 2 (K and V) × layers × KV heads × head size × tokens × batch × bytes per value. With grouped-query attention only the KV heads count. LLaMA 2 7B at 4,096 tokens in fp16 needs exactly 2 GiB per sequence.",
    "A cached step costs, per layer, the projections and FFN for ONE token plus 2·t·d for attention over t positions; an uncached step recomputes all t positions and their t² attention. Both include d·V for the head. These are counts of large products, a model for reasoning, not a benchmark.",
  ],
  connection: "The Learn lesson's “Compute and memory” section; the lab's performance explorer applies these formulas to GPT-2 and LLaMA 2 sizes.",
  formula: { caption: "Two estimates", expression: "bytes = 2 · L · h_kv · d_head · t · B · b\nmults_cached(t) = L · (2d² + 2d·d_kv + m·d·d_ff + 2·t·d) + d·V", where: [{ symbol: "m", meaning: "2 for a standard FFN, 3 for SwiGLU" }, { symbol: "d_kv", meaning: "h_kv · d_head" }] },
  shapes: [["shape, config", "numbers", "layers, heads, sizes, tokens"]],
  diagram: { caption: "Estimates summarise the cost of the loop.", highlight: ["estimates"] },
  worked: [
    { label: "LLaMA 2 7B, 4,096 tokens", working: "2·32·32·128·4096·2", result: `${L7.toLocaleString("en-US")} B = ${(L7 / 1024 ** 3).toFixed(0)} GiB` },
    { label: "LLaMA 2 70B (8 KV heads)", working: "2·80·8·128·4096·2", result: `${(kvCacheBytes({ layers: 80, kvHeads: 8, headDim: 128, tokens: 4096 }) / 1024 ** 3).toFixed(2)} GiB` },
    { label: "lesson model, cached step t = 10", working: "2·(256 + 256 + 160) + 96", result: stepMultiplications(10, TINY, true).toLocaleString("en-US") },
    { label: "same, uncached", working: "2·(10·512 + 2·100·8) + 96", result: stepMultiplications(10, TINY, false).toLocaleString("en-US") },
    { label: "cached t = 20 − t = 10", working: "attention still grows", result: (stepMultiplications(20, TINY, true) - stepMultiplications(10, TINY, true)).toLocaleString("en-US") },
    { label: "0 layers", working: "", result: errorText(() => kvCacheBytes({ layers: 0, kvHeads: 1, headDim: 1, tokens: 1 })) },
  ],
  trace: {
    snippet: "kv-cache-memory",
    caption: "kvCacheBytes(LLaMA 2 7B, 4,096 tokens)",
    steps: [
      { line: "const { layers, kvHeads, headDim, tokens, batch = 1, bytesPerValue = 2 } = shape;", title: "Defaults", note: "Batch 1, fp16.", tensors: [] },
      { line: 'whole(tokens, "tokens", 0);', title: "Validate", note: "Tokens may be 0 (an empty cache).", tensors: [] },
      { line: "const bytes = 2 * layers * kvHeads * headDim * tokens * batch * bytesPerValue;", title: "Multiply", note: "2 GiB.", tensors: [], values: [{ label: "bytes", value: L7.toLocaleString("en-US") }] },
    ],
  },
  interpretation: "Memory grows linearly with tokens and batch: long contexts and many users fill GPU memory with cache, not weights.",
  code: [
    { snippet: "kv-cache-memory", caption: "kvCacheBytes (lib/inference/cost.ts)" },
    { snippet: "step-multiplications", caption: "stepMultiplications, generationMultiplications" },
  ],
  walkthrough: [
    { snippet: "kv-cache-memory", line: "const bytes = 2 * layers * kvHeads * headDim * tokens * batch * bytesPerValue;", explanation: "The factor 2 is K and V." },
    { snippet: "kv-cache-memory", line: "if (!Number.isSafeInteger(bytes))", explanation: "Refuse instead of rounding." },
    { snippet: "step-multiplications", line: "const perToken = 2 * d * d + 2 * d * kvDim + ffnMatrices * d * dFf;", explanation: "Q and O are d×d; K and V are d×d_kv; the FFN has 2 or 3 matrices." },
    { snippet: "step-multiplications", line: "const perLayer = cached ? perToken + 2 * context * d : context * perToken + 2 * context * context * d;", explanation: "Linear versus quadratic in t." },
    { snippet: "step-multiplications", line: "let cached = stepMultiplications(promptLength, config, false);", explanation: "With a cache, the first token comes from one full prefill." },
  ],
  sharedCode: [],
  concepts: [
    { name: "Destructuring with defaults", why: "`batch = 1, bytesPerValue = 2` in the parameter pattern." },
    { name: "Safe integers", why: "Byte counts can exceed 2⁵³ for huge batches." },
    { name: "Conditional expressions", why: "One formula, two regimes." },
  ],
  complexity: { time: "O(1) per estimate; generationMultiplications is O(N) for N new tokens.", auxiliary: "O(1).", total: "O(1).", note: "" },
  mistakes: [
    { mistake: "Forgetting the factor 2", consequence: "Half the memory." },
    { mistake: "Counting query heads with GQA", consequence: "8× too much for LLaMA 2 70B." },
    { mistake: "Assuming the cache makes steps constant-cost", consequence: "Attention still grows with t." },
  ],
  related: related("cost-memory", "performance", "Cost, memory and latency"),
  quiz: arrange([
    { question: "LLaMA 2 7B's KV cache per token in fp16 is…", options: ["512 KiB", "2 GiB", "128 B", "4 KiB"], answer: 0, explanation: "2·32·32·128·2 = 524,288 B." },
    { question: "Doubling the batch doubles…", options: ["the cache memory", "the weights", "the vocabulary", "the head size"], answer: 0, explanation: "Linear." },
    { question: "A cached step's attention cost grows…", options: ["linearly with t", "quadratically with t", "not at all", "with V"], answer: 0, explanation: "2·t·d per layer." },
    { question: "Grouped-query attention reduces…", options: ["KV heads, so cache memory", "query heads", "layers", "vocabulary"], answer: 0, explanation: "Fewer KV heads." },
  ]),
};

// ── 12. Latency ──────────────────────────────────────────────────────────────

const TIMES = illustrativeTimeline(256, 6, { prefillMsPerToken: 0.05, decodeMsPerStep: 20, decodeMsPerContextToken: 0.002 });
const MET = latencyMetrics(TIMES);
const LATENCY: Content = {
  id: "latency",
  objectives: ["Compute TTFT, TPOT, total latency and throughput from token arrival times.", "Relate TTFT to prefill and TPOT to decode steps.", "Validate timing data."],
  concept: [
    "Given the arrival time of each output token (ms after the request), TTFT is the first time, TPOT is (last − first) / (N − 1) — the average gap, undefined for one token — total latency is the last time, and throughput is N divided by the total in seconds.",
    "An illustrative timeline makes the relation concrete: the first token costs a decode step plus prefill (proportional to the prompt), each later token a decode step plus a little per context token. Real numbers depend on hardware, batching and kernels; these functions compute the metrics, not the timings.",
  ],
  connection: "The Learn lesson's “Latency and throughput” section plots arrival curves; the lab's performance explorer computes these metrics for real model sizes.",
  formula: { caption: "Latency metrics", expression: "TTFT = t₁   TPOT = (t_N − t₁)/(N − 1)   throughput = N / t_N", where: [{ symbol: "tᵢ", meaning: "arrival time of output token i" }] },
  shapes: [
    ["times", "[N] ms", "non-decreasing"],
    ["metrics", "4 numbers", ""],
  ],
  diagram: { caption: "Latency metrics describe the loop from outside.", highlight: ["estimates", "loop"] },
  worked: [
    { label: "arrival times", working: "256-token prompt, illustrative model", result: row(TIMES) },
    { label: "TTFT", working: "20 + 256·0.05", result: `${num(MET.ttftMs)} ms` },
    { label: "TPOT", working: "(last − first)/5", result: `${num(MET.tpotMs ?? 0)} ms` },
    { label: "throughput", working: "6 / total", result: `${num(MET.tokensPerSecond)} tok/s` },
    { label: "[100, 90]", working: "", result: errorText(() => latencyMetrics([100, 90])) },
  ],
  trace: {
    snippet: "latency-metrics",
    caption: "latencyMetrics(the illustrative times)",
    steps: [
      { line: "const first = tokenTimesMs[0] ?? 0;", title: "First token", note: "TTFT.", tensors: [tt("times (ms)", [TIMES], ["t"], TIMES.map((_, i) => `#${i + 1}`), { highlightColumn: 0 }, 1)] },
      { line: "const last = tokenTimesMs[tokenTimesMs.length - 1] ?? 0;", title: "Last token", note: "Total latency.", tensors: [] },
      { line: "return { ttftMs: first, tpotMs: n > 1 ? (last - first) / (n - 1) : null, totalMs: last, tokensPerSecond: n / (last / 1000) };", title: "Metrics", note: `TPOT ${num(MET.tpotMs ?? 0)} ms.`, tensors: [], values: [{ label: "TTFT", value: `${num(MET.ttftMs)} ms` }, { label: "tok/s", value: num(MET.tokensPerSecond) }] },
    ],
  },
  interpretation: "A long prompt mainly raises TTFT; TPOT reflects the per-step cost that the KV cache keeps small.",
  code: [
    { snippet: "latency-metrics", caption: "latencyMetrics (lib/inference/cost.ts)" },
    { snippet: "illustrative-timeline", caption: "illustrativeTimeline" },
  ],
  walkthrough: [
    { snippet: "latency-metrics", line: "if (tokenTimesMs.length === 0) throw", explanation: "At least one token." },
    { snippet: "latency-metrics", line: "if (!tokenTimesMs.every((t, i) => Number.isFinite(t) && t > 0", explanation: "Positive, finite, non-decreasing." },
    { snippet: "latency-metrics", line: "return { ttftMs: first, tpotMs: n > 1 ? (last - first) / (n - 1) : null, totalMs: last, tokensPerSecond: n / (last / 1000) };", explanation: "N − 1 gaps; null rather than a fake number for one token." },
    { snippet: "illustrative-timeline", line: "let now = model.decodeMsPerStep + promptLength * model.prefillMsPerToken;", explanation: "The first token waits for the prefill." },
    { snippet: "illustrative-timeline", line: "now += model.decodeMsPerStep + (promptLength + s) * model.decodeMsPerContextToken;", explanation: "Each later step grows slightly with the context." },
  ],
  sharedCode: [],
  concepts: [
    { name: "null for undefined quantities", why: "TPOT of one token does not exist; null says so." },
    { name: "every with an index", why: "Checks ordering against the previous element." },
    { name: "Units in names", why: "`ttftMs`, `tokensPerSecond`: no unit confusion." },
  ],
  complexity: { time: "O(N).", auxiliary: "O(1).", total: "O(1) returned (four numbers).", note: "The timeline is O(N)." },
  mistakes: [
    { mistake: "Dividing by N", consequence: "TPOT too small." },
    { mistake: "Including TTFT in TPOT", consequence: "Mixes prefill with decode." },
    { mistake: "Treating illustrative timings as measurements", consequence: "Wrong conclusions about real systems." },
  ],
  related: related("latency", "performance", "Cost, memory and latency"),
  quiz: arrange([
    { question: "Times [200, 250, 300, 350]: TPOT is…", options: ["50 ms", "87.5 ms", "62.5 ms", "200 ms"], answer: 0, explanation: "Three gaps." },
    { question: "TTFT mostly reflects…", options: ["prefill", "the vocabulary", "TPOT", "the seed"], answer: 0, explanation: "The prompt is processed first." },
    { question: "TPOT for one token is…", options: ["undefined (null)", "0", "TTFT", "∞"], answer: 0, explanation: "No gaps." },
    { question: "Throughput is…", options: ["tokens per second", "ms per token", "bytes per token", "tokens per request"], answer: 0, explanation: "Rate." },
  ]),
};

export const LI_LESSON_CONTENT: readonly Content[] = [SOFTMAX, GREEDY_LESSON, TEMPERATURE, TOP_K, TOP_P, SAMPLING, PENALTY, LOOP, KV_CACHE, CACHED, COST, LATENCY];
