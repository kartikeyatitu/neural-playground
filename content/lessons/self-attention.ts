import {
  EXAMPLE_TOKENS,
  EXAMPLE_WEIGHTS,
  EXAMPLE_WK,
  EXAMPLE_WQ,
  EXAMPLE_WV,
  EXAMPLE_X,
  IT_FOCUS,
  IT_TOKENS_TIRED,
  IT_TOKENS_WIDE,
  IT_WEIGHTS_TIRED,
  IT_WEIGHTS_WIDE,
} from "../self-attention/example-data";
import { attentionCost } from "../../lib/attention/complexity";
import { createCausalMask, createPaddingMask, combineMasks } from "../../lib/attention/masks";
import { transposeMatrix } from "../../lib/attention/matrix";
import { selfAttention, selfAttentionWithPositions } from "../../lib/attention/self-attention";
import { softmax, softmaxWorking } from "../../lib/attention/softmax";
import { valueContributions } from "../../lib/attention/aggregation";
import { formatNumber } from "../../lib/embeddings/vector-math";
import type { Lesson, LessonChapter, TensorData } from "./types";

/**
 * Learn content for Module 04: Self-Attention.
 *
 * Every number in the worked example is computed when this module loads, by the same tested
 * functions in lib/attention that the lab and the course use: Q, K, V, Kᵀ, the scores, the scaled
 * and masked scores, softmax, the weights, the contributions, the outputs and the cost counts.
 * Only the inputs (X, Wq, Wk, Wv) are stored, in content/self-attention/example-data.ts; they are
 * small hand-chosen numbers, not trained parameters. The “it” example in §01 uses hand-made
 * illustrative weights and says so.
 *
 * Sources: Vaswani et al. (2017) “Attention Is All You Need”, §3.2.1–3.2.3, §4 and Table 1;
 * Bahdanau, Cho and Bengio (2015) “Neural Machine Translation by Jointly Learning to Align and
 * Translate”; Harvard NLP “The Annotated Transformer” (v2022); Stanford CS231n (Spring 2026),
 * Lecture 8 “Attention and Transformers”; PyTorch documentation for
 * torch.nn.functional.scaled_dot_product_attention and torch.nn.MultiheadAttention; Hugging Face
 * Transformers documentation (glossary, attention interface, KV cache); Dao et al. (2022)
 * “FlashAttention”; Jain and Wallace (2019) “Attention is not Explanation”; Wiegreffe and Pinter
 * (2019) “Attention is not not Explanation”; Xiong et al. (2020) “On Layer Normalization in the
 * Transformer Architecture”; Uszkoreit (2017), Google Research blog, “Transformer: A Novel Neural
 * Network Architecture for Language Understanding”.
 */

// ── Formatting ────────────────────────────────────────────────────────────────
const n = (value: number, digits = 2) => (Number.isInteger(value) ? formatNumber(value, 0) : formatNumber(value, digits));
const vec = (values: readonly number[], digits = 4) => `[${values.map((value) => n(value, digits)).join(", ")}]`;
/** A factor in a sum, with negatives in parentheses: “(−1)”. */
const factor = (value: number) => (value < 0 ? `(${n(value)})` : n(value));
/** “1·2 + 1·0 + … = 4”, with the total taken from the library's result, not recomputed. */
const dotWorking = (a: readonly number[], b: readonly number[], result: number) =>
  `${a.map((value, i) => `${factor(value)}·${factor(b[i] ?? 0)}`).join(" + ")} = ${n(result)}`;
/** A size in bytes as MiB or GiB, e.g. 2 147 483 648 → “2.0 GiB”. */
const bytes = (value: number) => (value >= 2 ** 30 ? `${formatNumber(value / 2 ** 30, 1)} GiB` : `${formatNumber(value / 2 ** 20, 1)} MiB`);
const big = (value: number) => {
  if (value >= 1e12) return `${(value / 1e12).toFixed(1)} trillion`;
  if (value >= 1e9) return `${(value / 1e9).toFixed(1)} billion`;
  if (value >= 1e6) return `${(value / 1e6).toFixed(1)} million`;
  return value.toLocaleString("en-US");
};

// ── The worked example, computed by lib/attention ─────────────────────────────
const TOKENS = [...EXAMPLE_TOKENS];
const columns = (prefix: string, count: number) => Array.from({ length: count }, (_, i) => `${prefix}${i}`);
const tensor = (name: string, values: readonly (readonly number[])[], rowLabels: readonly string[], columnLabels: readonly string[], digits = 2): TensorData => ({
  name,
  rowLabels,
  columnLabels,
  values,
  digits,
});

const D_MODEL = EXAMPLE_X[0].length;
const D_K = EXAMPLE_WQ[0].length;
const D_V = EXAMPLE_WV[0].length;
const MODEL_DIMS = columns("d", D_MODEL);

const base = selfAttention(EXAMPLE_X, EXAMPLE_WEIGHTS);
const causal = selfAttention(EXAMPLE_X, EXAMPLE_WEIGHTS, { causal: true });
const padded = selfAttention(EXAMPLE_X, EXAMPLE_WEIGHTS, { keyPadding: [true, true, false] });
const leftPadded = selfAttention(EXAMPLE_X, EXAMPLE_WEIGHTS, { causal: true, keyPadding: [false, true, true] });
const keyTransposed = transposeMatrix(base.key);

const X_T = tensor("X", EXAMPLE_X, TOKENS, MODEL_DIMS, 0);
const WQ_T = tensor("Wq", EXAMPLE_WQ, MODEL_DIMS, columns("c", D_K), 0);
const WK_T = tensor("Wk", EXAMPLE_WK, MODEL_DIMS, columns("c", D_K), 0);
const WV_T = tensor("Wv", EXAMPLE_WV, MODEL_DIMS, columns("c", D_V), 0);
const Q_T = tensor("Q", base.query, TOKENS, columns("c", D_K), 0);
const K_T = tensor("K", base.key, TOKENS, columns("c", D_K), 0);
const V_T = tensor("V", base.value, TOKENS, columns("c", D_V), 0);
const KT_T = tensor("Kᵀ", keyTransposed, columns("c", D_K), TOKENS, 0);
const S_T = tensor("S = QKᵀ", base.scores, TOKENS, TOKENS, 0);
const SCALED_T = tensor(`S / √${D_K}`, base.scaledScores, TOKENS, TOKENS, 2);
const A_T = tensor("A", base.weights, TOKENS, TOKENS, 4);
const O_T = tensor("O", base.output, TOKENS, columns("c", D_V), 4);

// §05: one cell of X·Wq, worked out.
const PROJECTION_ROW = 1;
const PROJECTION_COLUMN = 2;
const xRow = EXAMPLE_X[PROJECTION_ROW] ?? [];
const wqColumn = EXAMPLE_WQ.map((row) => row[PROJECTION_COLUMN] ?? 0);
const qCell = base.query[PROJECTION_ROW]?.[PROJECTION_COLUMN] ?? 0;

// §06: one score, worked out: query t₀ against key t₁.
const SCORE_QUERY = 0;
const SCORE_KEY = 1;
const scoreCell = base.scores[SCORE_QUERY]?.[SCORE_KEY] ?? 0;
const strongestKey = (row: readonly number[]) => row.indexOf(Math.max(...row));
/** A pair (i, j) whose scores differ in the two directions, to show S is not symmetric. */
const asymmetric = (() => {
  for (let i = 0; i < base.scores.length; i++) {
    for (let j = i + 1; j < base.scores.length; j++) {
      const ij = base.scores[i]?.[j] ?? 0;
      const ji = base.scores[j]?.[i] ?? 0;
      if (ij !== ji) return { i, j, ij, ji };
    }
  }
  return null;
})();
/** Which queries score highest against their own key. */
const selfScored = TOKENS.filter((_, i) => strongestKey(base.scores[i] ?? []) === i);
/** Which queries attend most to themselves, and which mostly to other tokens. */
const selfFocused = TOKENS.filter((_, i) => strongestKey(base.weights[i] ?? []) === i);
const otherFocused = TOKENS.filter((_, i) => strongestKey(base.weights[i] ?? []) !== i);

// §07: why √dₖ. Scores spread like √dₖ; the same pattern of scores, before and after scaling.
const SCALING_DIMS = [4, 16, 64, 256];
const scaledPattern = softmax([1, 0, -1]);
const scalingRows = SCALING_DIMS.map((d) => {
  const raw = softmax([Math.sqrt(d), 0, -Math.sqrt(d)]);
  const top = raw[0] ?? 0;
  return [String(d), n(Math.sqrt(d)), formatNumber(top, 4), formatNumber(top * (1 - top), 4), formatNumber(scaledPattern[0] ?? 0, 4)];
});

// §08: softmax of query t₀'s scaled scores, step by step.
const working0 = softmaxWorking(base.scaledScores[0] ?? []);

// §10: query t₀'s output as a weighted sum of the value rows.
const contributions0 = valueContributions(base.weights[0] ?? [], base.value);

// §12: masking after softmax (wrong) versus before (right), for query t₁.
const ROW = 1;
const zeroedAfter = (base.weights[ROW] ?? []).map((w, j) => (causal.allowed[ROW]?.[j] ? w : 0));
const zeroedSum = zeroedAfter.reduce((s, w) => s + w, 0);
const CAUSAL_6 = createCausalMask(6);

// §13: a batch of two sequences, the second padded; and left padding with a causal mask.
const LEFT_PADDED_MASK = combineMasks(createCausalMask(3), createPaddingMask([false, true, true], 3));

// §14: the same example with each positional method, and the effect of reordering the tokens.
const withNone = selfAttentionWithPositions(EXAMPLE_X, EXAMPLE_WEIGHTS, { method: "none" });
const withSinusoidal = selfAttentionWithPositions(EXAMPLE_X, EXAMPLE_WEIGHTS, { method: "sinusoidal" });
const withRope = selfAttentionWithPositions(EXAMPLE_X, EXAMPLE_WEIGHTS, { method: "rope" });
const ORDER = [1, 2, 0]; // the new sequence is t₁, t₂, t₀: t₀ moves from position 0 to position 2
const reorder = <T,>(rows: readonly T[]) => ORDER.map((i) => rows[i] as T);
const REORDERED_X = reorder(EXAMPLE_X);
const T0_NEW = ORDER.indexOf(0);
const orderCases = [
  {
    label: "No mask, no position",
    before: base.output[0] ?? [],
    after: selfAttention(REORDERED_X, EXAMPLE_WEIGHTS).output[T0_NEW] ?? [],
  },
  {
    label: "Causal mask, no position",
    before: causal.output[0] ?? [],
    after: selfAttention(REORDERED_X, EXAMPLE_WEIGHTS, { causal: true }).output[T0_NEW] ?? [],
  },
  {
    label: "Sinusoidal positions added to X",
    before: withSinusoidal.output[0] ?? [],
    after: selfAttentionWithPositions(REORDERED_X, EXAMPLE_WEIGHTS, { method: "sinusoidal" }).output[T0_NEW] ?? [],
  },
  {
    label: "RoPE on Q and K",
    before: withRope.output[0] ?? [],
    after: selfAttentionWithPositions(REORDERED_X, EXAMPLE_WEIGHTS, { method: "rope" }).output[T0_NEW] ?? [],
  },
];
const sameVector = (a: readonly number[], b: readonly number[]) => a.every((value, i) => Math.abs(value - (b[i] ?? Number.NaN)) < 1e-12);

// §15: cost of one head at model-like sizes (illustrative), and where attention overtakes the projections.
const COST_D_MODEL = 4096;
const COST_D_K = 128;
const COST_D_V = 128;
const COST_LENGTHS = [512, 2048, 8192, 32768, 131072];
/** The n at which n²·(dₖ + dᵥ) equals n·d_model·(2dₖ + dᵥ): depends entirely on the chosen dimensions. */
const crossoverLength = (dModel: number, dK: number, dV: number) => (dModel * (2 * dK + dV)) / (dK + dV);
const crossover = crossoverLength(COST_D_MODEL, COST_D_K, COST_D_V);
const exampleCrossover = crossoverLength(D_MODEL, D_K, D_V);
const exampleCost = attentionCost(EXAMPLE_X.length, D_MODEL, D_K, D_V);

const EXPERIMENT = "/learn/self-attention/experiment";

const CHAPTERS: readonly LessonChapter[] = [
  { title: "Foundations", sectionIds: ["what-is-attention", "why-attention", "query-key-value", "projections"] },
  { title: "Attention mathematics", sectionIds: ["matrix-multiplication", "attention-scores", "scaling", "softmax", "attention-weights"] },
  { title: "Computing attention", sectionIds: ["weighted-values", "attention-pipeline"] },
  { title: "Masking and position", sectionIds: ["causal-masking", "padding-masking", "position-and-attention"] },
  { title: "Transformer context", sectionIds: ["complexity"] },
];

export const selfAttentionLesson: Lesson = {
  moduleId: "self-attention",
  chapters: CHAPTERS,
  sections: [
    // ── 01 ────────────────────────────────────────────────────────────────────
    {
      id: "what-is-attention",
      title: "What is attention?",
      objective: "Describe attention as a learned, input-dependent way for each token to gather information from other tokens.",
      blocks: [
        {
          type: "paragraph",
          text: "After Modules 02 and 03, every token is a vector: its embedding, plus information about its position. Each vector was produced for its token alone. The vector for “it” is the same whether “it” refers to an animal, a street or the weather, because nothing has yet looked at the other tokens in the sentence.",
        },
        {
          type: "paragraph",
          text: "Attention is the step that looks. For each token, it computes how relevant every token in the sequence is, turns those relevance scores into weights that add up to 1, and builds a new vector as a weighted mix of information from those tokens. The result is a contextual representation: a vector for “it” that now carries information from the words around it.",
        },
        {
          type: "tokenFocus",
          caption: "Diagram 1: the same token, two contexts. Switch sentences to see where “it” might draw information from.",
          variants: [
            { label: "The animal didn't cross the street because it was too tired.", tokens: [...IT_TOKENS_TIRED], focus: IT_FOCUS, weights: [...IT_WEIGHTS_TIRED] },
            { label: "The animal didn't cross the street because it was too wide.", tokens: [...IT_TOKENS_WIDE], focus: IT_FOCUS, weights: [...IT_WEIGHTS_WIDE] },
          ],
          note: "Illustrative weights, made by hand for this lesson, not taken from a trained model; no real attention head is claimed to produce them. The example follows Google's 2017 Transformer blog post (Uszkoreit), which points out that “it” refers to the animal in one sentence and to the street in the other. Words are used as tokens for readability; a real tokenizer may split them differently.",
        },
        {
          type: "definitions",
          items: [
            { term: "Self-attention", definition: "Queries, keys and values all come from the same sequence: every token attends to tokens of its own sequence, including itself." },
            { term: "Cross-attention", definition: "Queries come from one sequence and keys and values from another, as when a translation decoder attends to the encoded source sentence." },
            { term: "Contextual representation", definition: "A token's output vector after attention: it depends on the other tokens, so the same token gets different vectors in different sentences." },
          ],
        },
        {
          type: "paragraph",
          text: "An influential early attention mechanism was proposed for translation by Bahdanau, Cho and Bengio (2015, “Neural Machine Translation by Jointly Learning to Align and Translate”): their decoder “decides parts of the source sentence to pay attention to” instead of relying on one fixed-length summary of the sentence. The Transformer (Vaswani et al., 2017, “Attention Is All You Need”) built a whole architecture from attention and used it in three ways: self-attention in the encoder, masked self-attention in the decoder, and encoder–decoder (cross-) attention between them (§3.2.3). This module is about self-attention; the arithmetic of cross-attention is identical, only the source of the keys and values differs.",
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “attention means the model understands which word matters”",
          text: "Attention is arithmetic on vectors: dot products, a softmax and a weighted sum. What it picks out depends entirely on learned weight matrices. The resulting weights are useful to inspect, but they are not a statement of what the model “means” (§09).",
        },
        {
          type: "check",
          questions: [
            {
              question: "What is the difference between self-attention and cross-attention?",
              options: [
                "In self-attention, queries, keys and values come from the same sequence; in cross-attention, keys and values come from a different sequence.",
                "Self-attention uses softmax and cross-attention does not.",
                "Cross-attention compares a token only with itself.",
                "Self-attention is used only during training.",
              ],
              answer: 0,
              explanation: "The computation is the same; what differs is where the keys and values come from. In self-attention every token attends within its own sequence.",
            },
          ],
        },
      ],
    },

    // ── 02 ────────────────────────────────────────────────────────────────────
    {
      id: "why-attention",
      title: "Why do Transformers need attention?",
      objective: "Explain the limits of processing tokens independently, and where attention sits in a Transformer block.",
      blocks: [
        {
          type: "paragraph",
          text: "Much of a Transformer processes each position on its own. The feed-forward network applies the same small network to every token vector separately, and layer normalization rescales each vector separately. If those were the only operations, no token could ever learn anything about its neighbours: “tired” could never inform “it”.",
        },
        {
          type: "paragraph",
          text: "Attention is the only place in a standard Transformer block where information moves between positions. Older sequence models moved information step by step: a recurrent network passes a state from token 1 to token 2 to token 3, so information from far back must survive many steps. Attention connects every pair of positions directly in one step, and all positions are computed in parallel. Vaswani et al. list this as a main motivation: self-attention has a constant path length between any two positions and needs no sequential steps (Table 1).",
        },
        {
          type: "flow",
          caption: "Where attention sits: one Transformer block (as in the original Transformer encoder)",
          steps: [
            { label: "Token vectors", kind: "data", detail: "[n, d_model]" },
            { label: "Self-attention: mixes information across positions", kind: "process" },
            { label: "Add & normalize", kind: "data", detail: "residual + layer norm" },
            { label: "Feed-forward: each position on its own", kind: "process" },
            { label: "Add & normalize", kind: "data", detail: "[n, d_model]" },
          ],
          note: "Each sub-layer's output is added back to its input (a residual connection). The original Transformer normalized after each addition (“Post-LN”); many later models normalize before each sub-layer (“Pre-LN”), compared by Xiong et al. (2020). Blocks are covered fully in Module 06; this module focuses on the attention step.",
        },
        {
          type: "table",
          caption: "Which operations in a block see more than one position",
          columns: ["Operation", "Looks at other positions?", "What it does"],
          rows: [
            ["Embedding lookup and position (Modules 02–03)", "No", "Turns each token and its position into a vector"],
            ["Self-attention (this module)", "Yes", "Each position builds a weighted mix of information from the positions it may attend to"],
            ["Feed-forward network", "No", "Transforms each position's vector with the same learned network"],
            ["Residual addition and layer normalization", "No", "Keep the original vector and rescale it, position by position"],
          ],
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “every layer of a Transformer mixes tokens”",
          text: "Only attention does. The feed-forward network, normalization and residual additions act on each position independently. Remove attention and every token's output depends on that token alone.",
        },
        {
          type: "check",
          questions: [
            {
              question: "In a standard Transformer block, which sub-layer lets one position use information from another?",
              options: ["Self-attention", "The feed-forward network", "Layer normalization", "The residual connection"],
              answer: 0,
              explanation: "The other sub-layers act on each position separately. Attention is where positions exchange information.",
            },
          ],
        },
      ],
    },

    // ── 03 ────────────────────────────────────────────────────────────────────
    {
      id: "query-key-value",
      title: "Understanding Query, Key and Value",
      objective: "Explain the separate jobs of queries, keys and values, and why one vector cannot do all three well.",
      blocks: [
        {
          type: "paragraph",
          text: "Attention needs three things from every token, and gets each from a different vector. A useful (if imperfect) picture is a search: you type a query, it is compared with the key of every document, and the matching documents' contents are what you read. In attention the matching is soft: every key matches a little, and the contents are blended in proportion.",
        },
        {
          type: "definitions",
          items: [
            { term: "Query (q)", definition: "What this token is looking for. It is compared with every key to decide how much to take from each token." },
            { term: "Key (k)", definition: "What this token offers for matching. A key that matches a query strongly earns its token a large weight." },
            { term: "Value (v)", definition: "The information this token passes on when it is attended to. Outputs are weighted mixes of values." },
          ],
        },
        {
          type: "paragraph",
          text: "Why not use each token's vector x as its query, key and value, as the simplified attention of Module 03 did? Then the scores would be S = X·Xᵀ, and that matrix is always symmetric: token a's score for b equals b's score for a, because xₐ · x_b = x_b · xₐ. Matching could never be one-sided. (The weights can still differ, because softmax normalizes each row separately, but the underlying scores are mirror images.)",
        },
        {
          type: "paragraph",
          text: "Separate learned matrices remove that constraint. With Q = X·Wq and K = X·Wk the scores are S = X·Wq·Wkᵀ·Xᵀ, which is not symmetric in general: what a token looks for (its query) can differ from what it offers (its key), so a pronoun's query can match a noun's key strongly while the noun's query matches the pronoun's key only weakly. The value projection Wv is independent of both. It decides what information a token passes forward when it is attended to, separately from how the matching is decided.",
        },
        {
          type: "table",
          caption: "The three roles in the worked example (computed below in §04)",
          columns: ["Role", "Made from", "Shape", "Used for"],
          rows: [
            ["Queries Q", "X · Wq", `[${EXAMPLE_X.length}, ${D_K}]`, "Compared with every key: rows of S = QKᵀ"],
            ["Keys K", "X · Wk", `[${EXAMPLE_X.length}, ${D_K}]`, "Compared with every query: columns of S = QKᵀ"],
            ["Values V", "X · Wv", `[${EXAMPLE_X.length}, ${D_V}]`, "Mixed by the weights: O = AV"],
          ],
        },
        {
          type: "callout",
          tone: "note",
          title: "Queries and keys must have the same width",
          text: "Every query is compared with every key by a dot product, so both have dₖ numbers. Values are never compared with anything, so their width dᵥ can differ. In the worked example dₖ = 4 and dᵥ = 2.",
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “Q, K and V are three different inputs”",
          text: "In self-attention they are three views of the same input rows X, made by three different learned matrices. Only in cross-attention do keys and values come from another sequence.",
        },
        {
          type: "check",
          questions: [
            {
              question: "Which of these must have the same width?",
              options: ["Queries and keys", "Keys and values", "Queries and values", "All three, always"],
              answer: 0,
              explanation: "Queries are compared with keys by dot products, which need equal lengths. Values only get mixed, so dᵥ can differ from dₖ.",
            },
          ],
        },
      ],
    },

    // ── 04 ────────────────────────────────────────────────────────────────────
    {
      id: "projections",
      title: "How learned projection matrices generate Q, K and V",
      objective: "Compute Q = XWq, K = XWk and V = XWv for the worked example, with every shape.",
      blocks: [
        {
          type: "formula",
          caption: "Three learned linear projections of the same input",
          expression: "Q = X·Wq     K = X·Wk     V = X·Wv",
          where: [
            { symbol: "X", meaning: `the input, one row per token: [n, d_model]. Here n = ${EXAMPLE_X.length} and d_model = ${D_MODEL}` },
            { symbol: "Wq, Wk", meaning: `learned matrices of shape [d_model, dₖ]; here [${D_MODEL}, ${D_K}]` },
            { symbol: "Wv", meaning: `a learned matrix of shape [d_model, dᵥ]; here [${D_MODEL}, ${D_V}]` },
            { symbol: "Q, K, V", meaning: `[n, dₖ], [n, dₖ] and [n, dᵥ]: one query, key and value per token` },
          ],
        },
        {
          type: "projection",
          caption: "Diagram 2: one input X, three separate learned projections",
          input: X_T,
          branches: [
            { role: "query", weight: WQ_T, output: Q_T },
            { role: "key", weight: WK_T, output: K_T },
            { role: "value", weight: WV_T, output: V_T },
          ],
          note: "Educational example: X and the three weight matrices are small hand-chosen numbers, not trained parameters. Q, K and V are computed from them by lib/attention (createQueryKeyValue).",
        },
        {
          type: "paragraph",
          text: `Each row of Q is one token's row of X times Wq: the projection acts on every token separately, with the same matrix. Token t₁ is ${vec(EXAMPLE_X[1] ?? [], 0)}, so its query is 2 × (row 1 of Wq) = ${vec(base.query[1] ?? [], 0)}. The shapes chain: [n, d_model] · [d_model, dₖ] gives [n, dₖ], because the inner sizes (d_model) match.`,
        },
        {
          type: "table",
          caption: "Diagram 3: every matrix and its shape in single-head self-attention",
          columns: ["Matrix", "Shape (general)", "Shape here", "Where it comes from"],
          rows: [
            ["X", "[n, d_model]", `[${EXAMPLE_X.length}, ${D_MODEL}]`, "Token embeddings (plus positions, §14)"],
            ["Wq, Wk", "[d_model, dₖ]", `[${D_MODEL}, ${D_K}]`, "Learned during training"],
            ["Wv", "[d_model, dᵥ]", `[${D_MODEL}, ${D_V}]`, "Learned during training"],
            ["Q, K", "[n, dₖ]", `[${EXAMPLE_X.length}, ${D_K}]`, "X·Wq and X·Wk"],
            ["V", "[n, dᵥ]", `[${EXAMPLE_X.length}, ${D_V}]`, "X·Wv"],
            ["S = QKᵀ, A", "[n, n]", `[${EXAMPLE_X.length}, ${EXAMPLE_X.length}]`, "Scores and weights: one per query–key pair"],
            ["O = AV", "[n, dᵥ]", `[${EXAMPLE_X.length}, ${D_V}]`, "One output per token"],
          ],
        },
        {
          type: "paragraph",
          text: "Where do Wq, Wk and Wv come from? They start as random numbers and are adjusted by gradient descent during training, together with every other parameter, so that the attention they produce helps predict the training data. Nobody designs them by hand; the small integers here only make the arithmetic easy to follow. The widths are design choices: in the original Transformer d_model = 512 and each of its 8 heads used dₖ = dᵥ = d_model / 8 = 64 (Vaswani et al., §3.2.2). Multi-head attention is Module 05; this module uses one head.",
        },
        {
          type: "callout",
          tone: "note",
          title: "Optional biases",
          text: "A projection may add a learned bias vector: Q = X·Wq + bq, where bq has dₖ numbers and is added to every row (broadcast over the sequence). PyTorch's nn.MultiheadAttention includes these biases by default; many recent language models leave them out. The worked example uses none.",
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “Wq, Wk and Wv are fixed formulas, like the sinusoidal encoding”",
          text: "They are learned parameters. Only their shapes are fixed by the architecture; their values come from training.",
        },
        {
          type: "check",
          questions: [
            {
              question: "X has shape [10, 64] and Wq has shape [64, 16]. What is the shape of Q?",
              options: ["[10, 16]", "[64, 16]", "[10, 64]", "[16, 10]"],
              answer: 0,
              explanation: "[n, d_model] · [d_model, dₖ] → [n, dₖ]: one 16-number query per token.",
            },
          ],
        },
        {
          type: "related",
          items: [{ label: "Q/K/V projection lab", href: `${EXPERIMENT}#projections`, kind: "experiment" }],
        },
      ],
    },

    // ── 05 ────────────────────────────────────────────────────────────────────
    {
      id: "matrix-multiplication",
      title: "Matrix multiplication and transpose",
      objective: "Multiply matrices entry by entry, check shape compatibility, and transpose a matrix.",
      blocks: [
        {
          type: "paragraph",
          text: "Everything in attention is built from one operation. In a matrix product A·B, the entry in row i, column j is the dot product of row i of A with column j of B: multiply matching numbers and add them up. That only works if a row of A is as long as a column of B, so the inner sizes must match: [r, m] · [m, c] gives [r, c].",
        },
        {
          type: "matmul",
          caption: `Diagram 4a: Q[${PROJECTION_ROW}][${PROJECTION_COLUMN}] is row ${PROJECTION_ROW} of X times column ${PROJECTION_COLUMN} of Wq`,
          left: X_T,
          right: WQ_T,
          result: Q_T,
          row: PROJECTION_ROW,
          column: PROJECTION_COLUMN,
          working: `${dotWorking(xRow, wqColumn, qCell)}`,
          note: "Every other entry of Q is computed the same way, with its own row and column.",
        },
        {
          type: "paragraph",
          text: "The transpose Kᵀ swaps rows and columns: row j of K becomes column j of Kᵀ, and the shape [n, dₖ] becomes [dₖ, n]. Attention needs it because the scores compare query rows with key rows. Q·Kᵀ multiplies row i of Q by column j of Kᵀ, which is row j of K: exactly the dot product of query i with key j.",
        },
        {
          type: "tensor",
          caption: `Kᵀ: the keys as columns, shape [dₖ, n] = [${D_K}, ${EXAMPLE_X.length}]`,
          tensor: KT_T,
          note: "Computed by transposeMatrix(K). Column t₀ of Kᵀ is row t₀ of K.",
        },
        {
          type: "table",
          caption: "Is the product defined? Check the inner sizes",
          columns: ["Product", "Shapes", "Inner sizes", "Result"],
          rows: [
            ["X·Wq", `[${EXAMPLE_X.length}, ${D_MODEL}] · [${D_MODEL}, ${D_K}]`, `${D_MODEL} = ${D_MODEL}`, `[${EXAMPLE_X.length}, ${D_K}]`],
            ["Q·Kᵀ", `[${EXAMPLE_X.length}, ${D_K}] · [${D_K}, ${EXAMPLE_X.length}]`, `${D_K} = ${D_K}`, `[${EXAMPLE_X.length}, ${EXAMPLE_X.length}]`],
            ["Q·K", `[${EXAMPLE_X.length}, ${D_K}] · [${EXAMPLE_X.length}, ${D_K}]`, `${D_K} ≠ ${EXAMPLE_X.length}`, "Not defined: K must be transposed"],
            ["A·V", `[${EXAMPLE_X.length}, ${EXAMPLE_X.length}] · [${EXAMPLE_X.length}, ${D_V}]`, `${EXAMPLE_X.length} = ${EXAMPLE_X.length}`, `[${EXAMPLE_X.length}, ${D_V}]`],
          ],
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “A·B and B·A are the same”",
          text: "Matrix multiplication is not commutative. B·A may not even be defined, and when it is, it is usually different. Order matters throughout attention: it is Q·Kᵀ, then A·V.",
        },
        {
          type: "check",
          questions: [
            {
              question: "Q has shape [6, 8]. What is the shape of Kᵀ if K has the same shape as Q, and what does Q·Kᵀ give?",
              options: ["Kᵀ is [8, 6]; Q·Kᵀ is [6, 6]", "Kᵀ is [6, 8]; Q·Kᵀ is [8, 8]", "Kᵀ is [8, 6]; Q·Kᵀ is [8, 8]", "Q·Kᵀ is not defined"],
              answer: 0,
              explanation: "Transposing [6, 8] gives [8, 6]; [6, 8] · [8, 6] → [6, 6], one score per query–key pair.",
            },
          ],
        },
      ],
    },

    // ── 06 ────────────────────────────────────────────────────────────────────
    {
      id: "attention-scores",
      title: "Calculating attention scores using QKᵀ",
      objective: "Compute the score matrix S = QKᵀ and read its rows as queries and its columns as keys.",
      blocks: [
        {
          type: "formula",
          caption: "Every query compared with every key",
          expression: "S = Q·Kᵀ      S[i][j] = qᵢ · kⱼ",
          where: [
            { symbol: "S", meaning: "the score matrix, [n, n]: row i holds query i's score for every key" },
            { symbol: "qᵢ · kⱼ", meaning: "the dot product of query i and key j: large when they point in similar directions and are long" },
          ],
        },
        {
          type: "matmul",
          caption: `Diagram 4b: the score of query ${TOKENS[SCORE_QUERY]} for key ${TOKENS[SCORE_KEY]} is row ${SCORE_QUERY} of Q times column ${SCORE_KEY} of Kᵀ`,
          left: Q_T,
          right: KT_T,
          result: S_T,
          row: SCORE_QUERY,
          column: SCORE_KEY,
          working: `q${SCORE_QUERY} · k${SCORE_KEY} = ${dotWorking(base.query[SCORE_QUERY] ?? [], base.key[SCORE_KEY] ?? [], scoreCell)}`,
          note: "Computed by calculateAttentionScores(Q, K), which multiplies Q by transposeMatrix(K).",
        },
        {
          type: "tensor",
          caption: "Diagram 5: the score matrix. Rows are queries, columns are keys.",
          tensor: S_T,
          note: `Each query's largest score is with a different key: ${TOKENS.map((t, i) => `${t} → ${TOKENS[strongestKey(base.scores[i] ?? [])]}`).join(", ")}. A token's score with itself is not automatically the largest in its row; here that happens only for ${selfScored.join(" and ") || "no token"}.`,
        },
        {
          type: "paragraph",
          text: `A dot product measures compatibility: it is positive when two vectors point in similar directions, near zero when they are unrelated (perpendicular), and negative when they point apart, and it grows with their lengths. Because queries and keys come from learned projections, “compatible” means whatever training made it mean. The matrix is n × n because there is one score for every ordered pair, and query i with key j is a different pair from query j with key i.${
            asymmetric
              ? ` S is usually not symmetric: here S[${asymmetric.i}][${asymmetric.j}] = ${n(asymmetric.ij)} but S[${asymmetric.j}][${asymmetric.i}] = ${n(asymmetric.ji)}.`
              : ""
          }`,
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “attention scores are probabilities”",
          text: "Scores are any real numbers: negative, larger than 1, not summing to anything in particular. Only after scaling and softmax (§07–08) do they become weights between 0 and 1 that sum to 1 across each row.",
        },
        {
          type: "check",
          questions: [
            {
              question: "In S = QKᵀ, what does the entry in row 2, column 0 mean?",
              options: [
                "How strongly query 2 matches key 0",
                "How strongly query 0 matches key 2",
                "The probability that token 2 follows token 0",
                "The value that token 2 passes to token 0",
              ],
              answer: 0,
              explanation: "Rows are queries, columns are keys. S[2][0] = q₂ · k₀.",
            },
          ],
        },
        {
          type: "related",
          items: [{ label: "Attention score lab", href: `${EXPERIMENT}#scores`, kind: "experiment" }],
        },
      ],
    },

    // ── 07 ────────────────────────────────────────────────────────────────────
    {
      id: "scaling",
      title: "Why divide by √dₖ?",
      objective: "Explain why dot products grow with dₖ, how that saturates softmax, and why √dₖ is the divisor.",
      blocks: [
        {
          type: "paragraph",
          text: "A dot product adds up dₖ products. If the components of q and k are independent with mean 0 and variance 1, each product has variance 1, so the sum has variance dₖ and a typical size (standard deviation) of √dₖ. Vaswani et al. give exactly this argument in a footnote to §3.2.1. Wider vectors therefore produce larger scores, even when nothing about the match has changed.",
        },
        {
          type: "paragraph",
          text: "Large scores push softmax into saturation: almost all the weight goes to the largest score and the rest get almost none. The weights then barely respond to changes in the scores, so training gets very small gradients through them. The authors “suspect that for large values of dₖ, the dot products grow large in magnitude, pushing the softmax function into regions where it has extremely small gradients” and so scale by 1/√dₖ. Dividing by the typical size √dₖ brings the spread of scores back to about 1, whatever dₖ is.",
        },
        {
          type: "formula",
          caption: "Scaled scores",
          expression: "S_scaled = S / √dₖ = S × (1/√dₖ)",
          where: [
            { symbol: "dₖ", meaning: `the width of the queries and keys; ${D_K} in the worked example, so every score is halved` },
            { symbol: "1/√dₖ", meaning: "the scale: implementations multiply by it, which is the same as dividing by √dₖ" },
          ],
        },
        {
          type: "tensor",
          caption: `Diagram 6: the worked example's scores divided by √${D_K} = ${n(Math.sqrt(D_K))}`,
          tensor: SCALED_T,
          note: `Computed by scaleAttentionScores(S, ${D_K}), which multiplies every score by 1/√${D_K} = ${n(1 / Math.sqrt(D_K))}.`,
        },
        {
          type: "table",
          caption: "Illustrative: three scores spread like one standard deviation (√dₖ, 0, −√dₖ), before and after scaling",
          columns: ["dₖ", "√dₖ", "Top weight, unscaled", "Sensitivity p(1 − p), unscaled", "Top weight, scaled"],
          rows: scalingRows,
        },
        {
          type: "paragraph",
          text: "As dₖ grows, the unscaled top weight heads for 1 and the sensitivity p(1 − p), which is how much that weight changes per unit change in its score, collapses towards 0. After scaling, the same pattern of scores gives the same, unsaturated weights for every dₖ. The numbers come from the library's softmax; the score pattern is chosen to illustrate the typical size, not taken from a model.",
        },
        {
          type: "callout",
          tone: "note",
          title: "A choice, not a law",
          text: "1/√dₖ is the standard default (also PyTorch's scaled_dot_product_attention, which multiplies by 1/√E where E is the query width). Some models use a different factor; the library exposes it as `scale`, a multiplier on QKᵀ.",
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “scaling changes which key gets the most attention”",
          text: "Dividing every score in a row by the same positive number keeps their order, so the most-attended key stays the same. Scaling changes how sharp or flat the distribution is.",
        },
        {
          type: "check",
          questions: [
            {
              question: "Why is the divisor √dₖ rather than dₖ?",
              options: [
                "Because the typical size (standard deviation) of a dot product of dₖ unit-variance components grows like √dₖ",
                "Because dₖ is always a perfect square",
                "Because softmax requires scores between 0 and 1",
                "Because dividing by dₖ would change which key scores highest",
              ],
              answer: 0,
              explanation: "The variance grows like dₖ, so the spread grows like √dₖ. Dividing by √dₖ brings the spread back to about 1; dividing by dₖ would over-shrink it as dₖ grows.",
            },
          ],
        },
      ],
    },

    // ── 08 ────────────────────────────────────────────────────────────────────
    {
      id: "softmax",
      title: "Understanding softmax",
      objective: "Turn one row of scores into weights step by step, using the numerically stable form.",
      blocks: [
        {
          type: "formula",
          caption: "Softmax of a row of scores",
          expression: "softmax(x)ᵢ = exp(xᵢ) / Σⱼ exp(xⱼ)",
          where: [
            { symbol: "exp", meaning: "the exponential function: always positive, and larger scores become much larger numbers" },
            { symbol: "Σⱼ exp(xⱼ)", meaning: "the total over the row; dividing by it makes the weights sum to 1" },
          ],
        },
        {
          type: "paragraph",
          text: "Exponentiating makes every score positive while keeping their order; dividing by the total normalizes them, so they sum to 1 and can be read as proportions. In attention, softmax is applied to each row separately, over the keys: each query gets its own distribution of weights over the keys. The columns do not sum to 1.",
        },
        {
          type: "softmax",
          caption: `Diagram 7: softmax of query ${TOKENS[0]}'s scaled scores, step by step`,
          labels: TOKENS,
          scores: base.scaledScores[0] ?? [],
          max: working0.max,
          shifted: working0.shifted,
          exponentials: working0.exponentials,
          total: working0.total,
          weights: working0.weights,
          note: "Every value is computed by softmaxWorking() in lib/attention. The weights are row t₀ of A.",
        },
        {
          type: "paragraph",
          text: "The stable form subtracts the row's maximum before exponentiating: softmax(x) = softmax(x − max(x)). Mathematically nothing changes, because the factor exp(−max) appears above and below the division and cancels. Numerically it matters a great deal: exp(1000) overflows to infinity in 64-bit floating point, but after subtracting the maximum every exponent is at most 0, every exponential lies between 0 and 1, the largest is exactly 1, and the total is at least 1.",
        },
        {
          type: "table",
          caption: "Why the stable form is needed",
          columns: ["Scores", "Naive exp(x)", "Stable exp(x − max)", "Weights"],
          rows: [
            ...[
              [2, 1, 0],
              [1002, 1001, 1000],
            ].map((scores) => {
              const naive = scores.map((x) => Math.exp(x));
              return [
                vec(scores, 0),
                naive.every(Number.isFinite) ? vec(naive, 2) : `[${naive.map((x) => (Number.isFinite(x) ? n(x, 2) : "∞")).join(", ")}]: overflow`,
                vec(softmaxWorking(scores).exponentials, 2),
                vec(softmax(scores), 4),
              ];
            }),
          ],
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “softmax decides which tokens are relevant”",
          text: "Softmax only normalizes. Relevance was decided by the scores, which came from the learned projections. Softmax keeps the scores' order and turns their differences into proportions.",
        },
        {
          type: "check",
          questions: [
            {
              question: "What does subtracting the maximum score before softmax change?",
              options: [
                "Nothing mathematically; it only prevents overflow",
                "It makes the largest weight exactly 1",
                "It removes the largest score from the distribution",
                "It makes the weights sum to 0",
              ],
              answer: 0,
              explanation: "exp(x − m) / Σ exp(xⱼ − m) equals exp(x) / Σ exp(xⱼ): the factor exp(−m) cancels. It keeps every exponent ≤ 0, so nothing overflows.",
            },
          ],
        },
        {
          type: "related",
          items: [{ label: "Scaling and softmax lab", href: `${EXPERIMENT}#softmax`, kind: "experiment" }],
        },
      ],
    },

    // ── 09 ────────────────────────────────────────────────────────────────────
    {
      id: "attention-weights",
      title: "Attention weights and heatmaps",
      objective: "Read an attention heatmap by rows and columns, and state what attention weights can and cannot tell you.",
      blocks: [
        {
          type: "paragraph",
          text: "Applying softmax to every row of the scaled scores gives the attention matrix A, shape [n, n]. Row i is query i's distribution over the keys: non-negative weights that sum to 1. Column j shows how much each query takes from key j; columns are not normalized, so a key can receive a lot of attention in total or almost none.",
        },
        {
          type: "attention",
          caption: "Diagram 8: the attention weights A of the worked example. Choose a query to see its distribution.",
          rowLabels: TOKENS,
          columnLabels: TOKENS,
          weights: base.weights,
          note: "Computed by selfAttention(X, weights) in lib/attention. Educational example: hand-chosen inputs, not a trained model.",
        },
        {
          type: "list",
          items: [
            "Read across a row: where one query's attention goes. Each row sums to 1.",
            "Read down a column: which queries draw on one key. Columns need not sum to 1.",
            `The diagonal is each token attending to itself. It is not special in the arithmetic: here ${selfFocused.join(" and ") || "no token"} attend${selfFocused.length === 1 ? "s" : ""} most to ${selfFocused.length === 1 ? "itself" : "themselves"}, and ${otherFocused.join(" and ") || "no token"} most to another token.`,
            "A flat row spreads information evenly; a peaked row copies mostly from one key.",
          ],
        },
        {
          type: "callout",
          tone: "note",
          title: "Attention weights are not a full explanation",
          text: "It is tempting to read a heatmap as “the model looked at this word because of that”. Jain and Wallace (2019, “Attention is not Explanation”) found that attention weights often do not line up with other measures of importance and that very different weights can give the same prediction; Wiegreffe and Pinter (2019, “Attention is not not Explanation”) showed that this does not make weights useless, but that claims need careful testing. A weight says how much of a value vector was mixed in at one layer and one head. It does not show what that value contained, what the rest of the network did with it, or why.",
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “a high weight means the model thinks that word is important”",
          text: "A weight is how much one value vector contributes to one output in one head and one layer. Real models stack many layers and heads, and residual connections carry information around attention entirely.",
        },
        {
          type: "check",
          questions: [
            {
              question: "Which of these is always true of an attention matrix without masking?",
              options: ["Every row sums to 1", "Every column sums to 1", "It is symmetric", "The diagonal holds the largest weights"],
              answer: 0,
              explanation: "Softmax is applied to each row (each query), so rows sum to 1. Columns, symmetry and the diagonal depend on the data.",
            },
          ],
        },
        {
          type: "related",
          items: [{ label: "Heatmap and output lab", href: `${EXPERIMENT}#heatmap`, kind: "experiment" }],
        },
      ],
    },

    // ── 10 ────────────────────────────────────────────────────────────────────
    {
      id: "weighted-values",
      title: "Weighted aggregation of values",
      objective: "Compute each output as a weighted sum of the value vectors, O = AV.",
      blocks: [
        {
          type: "formula",
          caption: "Each output is a weighted mix of the values",
          expression: "oᵢ = Σⱼ A[i][j] · vⱼ      O = A·V",
          where: [
            { symbol: "A[i][j]", meaning: "how much query i takes from token j (row i of A sums to 1)" },
            { symbol: "vⱼ", meaning: `token j's value vector, dᵥ = ${D_V} numbers` },
            { symbol: "O", meaning: `the outputs, [n, dᵥ] = [${EXAMPLE_X.length}, ${D_V}]: one new vector per token` },
          ],
        },
        {
          type: "contributions",
          caption: `Diagram 9: the output for query ${TOKENS[0]}, value by value`,
          query: TOKENS[0] ?? "",
          keys: TOKENS,
          weights: base.weights[0] ?? [],
          values: base.value,
          contributions: contributions0,
          output: base.output[0] ?? [],
          note: "Contributions from valueContributions(); the output is row t₀ of O from selfAttention(). Their sum matches to the last digit.",
        },
        {
          type: "paragraph",
          text: `Query t₀ gives most weight to t₁, so its output ${vec(base.output[0] ?? [])} sits closest to t₁'s value ${vec(base.value[1] ?? [], 0)}. Because the weights are non-negative and sum to 1, every output is a weighted average of the values: each of its numbers lies between the smallest and largest of that column of V. Attention can blend information; it cannot produce values outside that range (later layers can).`,
        },
        {
          type: "tensor",
          caption: `O = AV: the outputs for all three tokens, shape [${EXAMPLE_X.length}, ${D_V}]`,
          tensor: O_T,
          note: "Computed by aggregateValues(A, V). These are the contextual representations: each token's output now depends on the other tokens' values.",
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “the output is the most-attended token's value”",
          text: "The output mixes all values in proportion to their weights. Only when one weight is 1 and the rest 0, as for the first token under a causal mask (§12), does it copy a single value.",
        },
        {
          type: "check",
          questions: [
            {
              question: "With weights [0.5, 0.5, 0] and values [2, 0], [0, 4], [9, 9], what is the output?",
              options: ["[1, 2]", "[2, 4]", "[11, 13]", "[3.67, 4.33]"],
              answer: 0,
              explanation: "0.5·[2, 0] + 0.5·[0, 4] + 0·[9, 9] = [1, 2]. A zero weight contributes nothing.",
            },
          ],
        },
      ],
    },

    // ── 11 ────────────────────────────────────────────────────────────────────
    {
      id: "attention-pipeline",
      title: "The complete scaled dot-product attention pipeline",
      objective: "Put the steps together, with the shape of every intermediate matrix, and tell scaled dot-product attention from self-attention.",
      blocks: [
        {
          type: "formula",
          caption: "Scaled dot-product attention (Vaswani et al., 2017, Equation 1, with an optional mask M)",
          expression: "Attention(Q, K, V) = softmax(Q·Kᵀ / √dₖ + M) · V",
          where: [
            { symbol: "Q, K, V", meaning: "queries [n, dₖ], keys [n, dₖ] and values [n, dᵥ]" },
            { symbol: "M", meaning: "the mask, [n, n]: 0 where attention is allowed, −∞ where it is blocked (§12–13); all 0 when nothing is masked" },
            { symbol: "softmax", meaning: "applied to each row, over the keys" },
          ],
        },
        {
          type: "flow",
          caption: "Diagram 13: the whole pipeline, with each matrix's shape",
          steps: [
            { label: "X", kind: "data", detail: `[n, d_model] = [${EXAMPLE_X.length}, ${D_MODEL}]` },
            { label: "· Wq, Wk, Wv", kind: "process" },
            { label: "Q, K, V", kind: "data", detail: `[${EXAMPLE_X.length}, ${D_K}], [${EXAMPLE_X.length}, ${D_K}], [${EXAMPLE_X.length}, ${D_V}]` },
            { label: "Q·Kᵀ", kind: "process" },
            { label: "S", kind: "data", detail: `[${EXAMPLE_X.length}, ${EXAMPLE_X.length}]` },
            { label: "× 1/√dₖ, + M", kind: "process" },
            { label: "Masked scores", kind: "data", detail: `[${EXAMPLE_X.length}, ${EXAMPLE_X.length}]` },
            { label: "softmax per row", kind: "process" },
            { label: "A", kind: "data", detail: `[${EXAMPLE_X.length}, ${EXAMPLE_X.length}]` },
            { label: "· V", kind: "process" },
            { label: "O", kind: "data", detail: `[${EXAMPLE_X.length}, ${D_V}]` },
          ],
          note: "Shapes are those of the worked example: n = 3, d_model = 3, dₖ = 4, dᵥ = 2.",
        },
        {
          type: "table",
          caption: "The worked example from start to finish (no mask), every value computed by lib/attention",
          columns: ["Step", "Result", "Shape"],
          rows: [
            ["X (input)", EXAMPLE_X.map((row) => vec(row, 0)).join(" "), `[${EXAMPLE_X.length}, ${D_MODEL}]`],
            ["Q = X·Wq", base.query.map((row) => vec(row, 0)).join(" "), `[${EXAMPLE_X.length}, ${D_K}]`],
            ["K = X·Wk", base.key.map((row) => vec(row, 0)).join(" "), `[${EXAMPLE_X.length}, ${D_K}]`],
            ["V = X·Wv", base.value.map((row) => vec(row, 0)).join(" "), `[${EXAMPLE_X.length}, ${D_V}]`],
            ["S = Q·Kᵀ", base.scores.map((row) => vec(row, 0)).join(" "), `[${EXAMPLE_X.length}, ${EXAMPLE_X.length}]`],
            [`S / √${D_K}`, base.scaledScores.map((row) => vec(row, 2)).join(" "), `[${EXAMPLE_X.length}, ${EXAMPLE_X.length}]`],
            ["A = softmax(rows)", base.weights.map((row) => vec(row)).join(" "), `[${EXAMPLE_X.length}, ${EXAMPLE_X.length}]`],
            ["O = A·V", base.output.map((row) => vec(row)).join(" "), `[${EXAMPLE_X.length}, ${D_V}]`],
          ],
        },
        {
          type: "tensor",
          caption: "The attention weights A of the worked example",
          tensor: A_T,
          note: "Row t₀ is the softmax worked out in §08.",
        },
        {
          type: "paragraph",
          text: "Two operations are easy to confuse. Scaled dot-product attention takes Q, K and V as given; it does not care where they came from (in cross-attention, K and V come from another sequence). Self-attention takes the input X and the projection weights, makes Q, K and V from the same X, and then runs scaled dot-product attention. The library keeps them separate: `scaledDotProductAttention(Q, K, V)` and `selfAttention(X, weights)`.",
        },
        {
          type: "callout",
          tone: "note",
          title: "Training-only steps are not part of the formula",
          text: "During training, many implementations apply dropout to the attention weights (PyTorch's scaled_dot_product_attention has a dropout_p argument). At inference it is switched off, and it is not part of Equation 1. This lesson computes the inference formula.",
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “softmax is applied to the whole matrix at once”",
          text: "Softmax runs over each query's row of scores, the key dimension. Normalizing the whole matrix, or the columns, gives different and wrong weights.",
        },
        {
          type: "check",
          questions: [
            {
              question: "In what order are the operations applied?",
              options: [
                "Q·Kᵀ, scale, mask, softmax, multiply by V",
                "Softmax, Q·Kᵀ, scale, mask, multiply by V",
                "Q·Kᵀ, softmax, mask, scale, multiply by V",
                "Multiply by V, Q·Kᵀ, softmax, scale, mask",
              ],
              answer: 0,
              explanation: "Scores first, then scaling, then the mask (so blocked keys become −∞), then softmax over each row, then the weighted sum of values.",
            },
          ],
        },
        {
          type: "related",
          items: [{ label: "Complete pipeline lab", href: `${EXPERIMENT}#pipeline`, kind: "experiment" }],
        },
      ],
    },

    // ── 12 ────────────────────────────────────────────────────────────────────
    {
      id: "causal-masking",
      title: "Causal masking",
      objective: "Build the causal mask, apply it before softmax, and explain when attention is causal and when it is bidirectional.",
      blocks: [
        {
          type: "paragraph",
          text: "A language model that generates text predicts each token from the tokens before it. During training it sees whole sentences at once, so something must stop position i from reading positions after i; otherwise predicting the next word would be trivial copying. The causal mask does this: query i may attend to keys 0 … i (itself and earlier) and never to later keys. Vaswani et al. describe it for the decoder: “masking out (setting to −∞) all values in the input of the softmax which correspond to illegal connections” (§3.2.3).",
        },
        {
          type: "mask",
          caption: "Diagram 10: the causal mask for six positions: lower-triangular, including the diagonal",
          rowLabels: columns("q", 6),
          columnLabels: columns("k", 6),
          allowed: CAUSAL_6,
          note: "createCausalMask(6). Query 0 sees one key; query 5 sees all six: 1 + 2 + … + 6 = 21 allowed cells out of 36.",
        },
        {
          type: "tensor",
          caption: "The worked example's scaled scores after the causal mask: future keys become −∞",
          tensor: tensor(`S / √${D_K} + M`, causal.maskedScores, TOKENS, TOKENS, 2),
          note: "applyAttentionMask(scaledScores, causalMask). Allowed scores are unchanged.",
        },
        {
          type: "attention",
          caption: "Causal attention weights: blocked cells get weight 0 (✗)",
          rowLabels: TOKENS,
          columnLabels: TOKENS,
          weights: causal.weights,
          allowed: causal.allowed,
          note: `selfAttention(X, weights, { causal: true }). Query t₀ can only see itself, so its weight is 1 and its output is exactly its own value ${vec(causal.output[0] ?? [], 0)}. Query t₂ already saw every key, so its row is unchanged.`,
        },
        {
          type: "paragraph",
          text: `Why mask before softmax rather than after? exp(−∞) = 0, so a −∞ score gets weight exactly 0, and the remaining weights are renormalized to sum to 1. Zeroing weights after softmax would leave the row summing to less than 1. For query t₁: masking first gives ${vec(causal.weights[ROW] ?? [])}; zeroing afterwards gives ${vec(zeroedAfter)}, which sums to ${formatNumber(zeroedSum, 4)}.`,
        },
        {
          type: "table",
          caption: "Bidirectional versus causal self-attention",
          columns: ["Where", "Mask", "Each position sees", "Examples"],
          rows: [
            ["Encoder self-attention", "None (padding only)", "Every position, before and after it", "Transformer encoder, BERT"],
            ["Decoder self-attention", "Causal", "Itself and earlier positions", "Transformer decoder, GPT-style decoder-only models"],
            ["Encoder–decoder (cross-) attention", "None (padding only)", "Every position of the source sequence", "Transformer decoder attending to the encoder"],
          ],
        },
        {
          type: "callout",
          tone: "note",
          title: "−∞ is a concept; code may use a very negative number",
          text: "In exact arithmetic −∞ gives weight 0. Some implementations use a large finite negative number instead: The Annotated Transformer fills masked scores with −1e9, which gives a weight that is 0 to many decimal places. The difference matters only when a whole row is masked (§13).",
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “the causal mask removes future tokens from the input”",
          text: "Future tokens are still in X and still get their own queries, keys and values. The mask only stops earlier queries from attending to them.",
        },
        {
          type: "check",
          questions: [
            {
              question: "With a causal mask on 4 tokens, which keys may query 2 attend to?",
              options: ["Keys 0, 1 and 2", "Keys 0 and 1", "Keys 2 and 3", "All four keys"],
              answer: 0,
              explanation: "allowed[i][j] = j ≤ i: query 2 sees itself and the two earlier positions.",
            },
            {
              question: "Why is the mask applied before softmax?",
              options: [
                "So blocked keys get weight exactly 0 and the remaining weights still sum to 1",
                "Because softmax cannot handle positive numbers",
                "To make the computation faster",
                "So the diagonal is always 1",
              ],
              answer: 0,
              explanation: "A −∞ score exponentiates to 0, and the division renormalizes over the allowed keys only.",
            },
          ],
        },
        {
          type: "related",
          items: [{ label: "Masking lab: causal", href: `${EXPERIMENT}#masks`, kind: "experiment" }],
        },
      ],
    },

    // ── 13 ────────────────────────────────────────────────────────────────────
    {
      id: "padding-masking",
      title: "Padding masking",
      objective: "Explain why padding keys are masked, state the library's mask convention, and handle a fully masked row.",
      blocks: [
        {
          type: "paragraph",
          text: "Sentences have different lengths, but a batch is processed as one rectangular array, so shorter sequences are filled up with padding tokens. Padding is not text: no real token should take information from it. A key padding mask blocks the padding keys for every query, so their weight is 0.",
        },
        {
          type: "mask",
          caption: "Diagram 11: the worked example as a sequence of two real tokens and one padding token",
          rowLabels: ["t₀", "t₁", "[PAD]"],
          columnLabels: ["t₀", "t₁", "[PAD]"],
          allowed: padded.allowed,
          note: "createPaddingMask([true, true, false], 3): one row per query, the same key pattern repeated.",
        },
        {
          type: "attention",
          caption: "Weights with the padding key masked",
          rowLabels: ["t₀", "t₁", "[PAD]"],
          columnLabels: ["t₀", "t₁", "[PAD]"],
          weights: padded.weights,
          allowed: padded.allowed,
          note: "selfAttention(X, weights, { keyPadding: [true, true, false] }). The [PAD] query still gets a row of weights and an output; its output is computed but ignored downstream (for example, excluded from the loss).",
        },
        {
          type: "table",
          caption: "Mask conventions differ: what does true (or 1) mean?",
          columns: ["Where", "Argument", "true / 1 means", "false / 0 means"],
          rows: [
            ["This library (lib/attention)", "`mask`, `keyPadding`", "may attend / real token", "blocked / padding"],
            ["PyTorch scaled_dot_product_attention", "attn_mask (boolean)", "“should take part in attention”", "blocked"],
            ["PyTorch nn.MultiheadAttention", "attn_mask (boolean)", "“not allowed to attend”", "allowed"],
            ["PyTorch nn.MultiheadAttention", "key_padding_mask", "the key “will be ignored”", "attended"],
            ["Hugging Face Transformers", "attention_mask", "“should be attended to”", "“a padded value”"],
            ["The Annotated Transformer", "mask", "allowed (masked_fill where mask == 0)", "blocked"],
          ],
        },
        {
          type: "paragraph",
          text: "Masks can also be written additively, as the M in softmax(S/√dₖ + M): 0 where allowed, −∞ where blocked. PyTorch accepts such float masks and adds them to the scores. Whatever the convention, read the documentation: a mask with the opposite meaning blocks exactly the tokens it should allow. In frameworks a key padding mask of shape [batch, n] is broadcast, conceptually repeated, across every query row and every head; here it is repeated across the query rows only.",
        },
        {
          type: "mask",
          caption: "Left padding with a causal mask: the first query may attend to no key at all",
          rowLabels: ["[PAD]", "t₁", "t₂"],
          columnLabels: ["[PAD]", "t₁", "t₂"],
          allowed: LEFT_PADDED_MASK,
          note: "combineMasks(createCausalMask(3), createPaddingMask([false, true, true], 3)). Query 0 may only see key 0 (causal), and key 0 is padding.",
        },
        {
          type: "paragraph",
          text: `A row with every key blocked is fully masked. Its softmax is undefined: every exponential is exp(−∞) = 0, so the division is 0/0. Implementations disagree on what to return: exact −∞ arithmetic gives NaN (not a number), and implementations that use a large negative number such as −1e9 instead give equal weights across the row. This library handles the row explicitly: weights ${vec(leftPadded.weights[0] ?? [], 0)}, output ${vec(leftPadded.output[0] ?? [], 0)}, and the flag fullyMaskedRows = [${leftPadded.fullyMaskedRows.join(", ")}]. NaN never reaches the output; the flag tells the caller which rows carry no information.`,
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “padding and causal masks are the same thing”",
          text: "A padding mask depends on the data (where the padding is) and blocks keys for every query. A causal mask depends only on positions and blocks future keys. They answer different questions and are often combined.",
        },
        {
          type: "check",
          questions: [
            {
              question: "In this library, what does keyPadding = [true, true, false] mean?",
              options: [
                "Keys 0 and 1 are real tokens; key 2 is padding and gets weight 0",
                "Keys 0 and 1 are padding",
                "Query 2 is blocked from everything",
                "The mask must be inverted before use",
              ],
              answer: 0,
              explanation: "true means a real token that may be attended to; false marks padding. PyTorch's key_padding_mask uses the opposite meaning.",
            },
            {
              question: "What does this library return for a query whose keys are all masked?",
              options: ["Zero weights, a zero output and fullyMaskedRows set for that row", "NaN", "Equal weights over all keys", "An error for the whole sequence"],
              answer: 0,
              explanation: "Softmax over all −∞ is undefined, so the row is handled explicitly and flagged instead of producing NaN.",
            },
          ],
        },
        {
          type: "related",
          items: [{ label: "Masking lab: padding", href: `${EXPERIMENT}#masks`, kind: "experiment" }],
        },
      ],
    },

    // ── 14 ────────────────────────────────────────────────────────────────────
    {
      id: "position-and-attention",
      title: "How positional information integrates with attention",
      objective: "Show why attention alone ignores order, and compare adding positions to X with rotating Q and K (RoPE).",
      blocks: [
        {
          type: "paragraph",
          text: "Nothing in Q·Kᵀ, softmax or A·V refers to positions: every step treats the rows as a set. Without a mask and without positional information, self-attention is permutation-equivariant: reorder the input tokens and the outputs are reordered the same way, each token's output unchanged (Module 03, §02). A causal mask changes that, because it ties each query to the keys at or before its own position. Explicit positional information changes it further, by making the vectors themselves depend on position.",
        },
        {
          type: "table",
          caption: `Does token t₀'s output change when it moves from position 0 to position ${T0_NEW}? (the sequence is reordered to t₁, t₂, t₀)`,
          columns: ["Setting", "Output of t₀ at position 0", `Output of t₀ at position ${T0_NEW}`, "Same?"],
          rows: orderCases.map((c) => [c.label, vec(c.before), vec(c.after), sameVector(c.before, c.after) ? "Yes" : "No"]),
        },
        {
          type: "flow",
          caption: "Diagram 12a: additive positions (learned or sinusoidal) enter before the projections",
          steps: [
            { label: "Embeddings E", kind: "data", detail: "[n, d_model]" },
            { label: "+ P (one vector per position)", kind: "process" },
            { label: "X = E + P", kind: "data", detail: "[n, d_model]" },
            { label: "· Wq, Wk, Wv", kind: "process" },
            { label: "Q, K, V all carry position", kind: "data" },
          ],
        },
        {
          type: "flow",
          caption: "Diagram 12b: RoPE enters after the projections, on queries and keys only",
          steps: [
            { label: "Embeddings E = X", kind: "data", detail: "[n, d_model]" },
            { label: "· Wq, Wk, Wv", kind: "process" },
            { label: "Q, K, V", kind: "data" },
            { label: "rotate qᵢ and kⱼ by their positions", kind: "process" },
            { label: "Rotated Q, K; V unchanged", kind: "data" },
          ],
        },
        {
          type: "table",
          caption: "The worked example's raw scores with each positional method (computed by selfAttentionWithPositions)",
          columns: ["Method", "Where position enters", "Scores S (rows t₀, t₁, t₂)"],
          rows: [
            ["None", "Nowhere", withNone.scores.map((row) => vec(row, 3)).join(" ")],
            ["Sinusoidal (added)", "X = E + P, before the projections", withSinusoidal.scores.map((row) => vec(row, 3)).join(" ")],
            ["RoPE (rotation)", "Q and K, after the projections", withRope.scores.map((row) => vec(row, 3)).join(" ")],
          ],
        },
        {
          type: "paragraph",
          text: "With RoPE, position 0 is not rotated, so the scores between query t₀ and key t₀ are unchanged, and every score depends on the offset between query and key positions rather than on the positions themselves (Module 03, §10–11). With additive positions, the position vectors flow through all three projections, so values carry position as well. Each method should be applied once, in its own place; the library takes a single positional option so a sequence cannot receive both an added position and a rotation by mistake.",
        },
        {
          type: "callout",
          tone: "note",
          title: "Models differ",
          text: "The original Transformer added sinusoidal encodings; BERT and GPT-2 add learned position embeddings; LLaMA-family models apply RoPE to queries and keys; other methods (such as ALiBi or T5's relative bias) add a bias to the scores instead. Module 03 compares them.",
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “self-attention knows the order of the tokens”",
          text: "On its own it does not. Without a mask or positional information, reordering the tokens only reorders the outputs. Order has to come from the mask or from positional information.",
        },
        {
          type: "check",
          questions: [
            {
              question: "Which vectors does RoPE change?",
              options: ["Queries and keys", "Values only", "The input X", "Queries, keys and values"],
              answer: 0,
              explanation: "RoPE rotates queries and keys so their dot products depend on relative position. Values, and X, are left unchanged.",
            },
          ],
        },
      ],
    },

    // ── 15 ────────────────────────────────────────────────────────────────────
    {
      id: "complexity",
      title: "Computational complexity, memory, FlashAttention and KV cache",
      objective: "Count the multiplications of each attention step, see which grow with n², and describe what FlashAttention and the KV cache change.",
      blocks: [
        {
          type: "paragraph",
          text: "Counting the multiplications in each matrix product shows how the cost grows. These are simplified counts: they include only the multiplications of the matrix products and leave out the roughly equal number of additions, the biases, the scaling, the n² exponentials of softmax, memory traffic and everything an optimized kernel does differently. They are not runtime FLOPs or memory use; they show the shape of the growth.",
        },
        {
          type: "table",
          caption: "Simplified multiplication counts for one head on one sequence (attentionCost in lib/attention)",
          columns: ["Step", "Count", "Grows with n like", "Worked example (n = 3)"],
          rows: [
            ["Projections Q, K, V", "n · d_model · (2dₖ + dᵥ)", "n", String(exampleCost.projectionMultiplications)],
            ["Scores Q·Kᵀ", "n² · dₖ", "n²", String(exampleCost.scoreMultiplications)],
            ["Aggregation A·V", "n² · dᵥ", "n²", String(exampleCost.aggregationMultiplications)],
            ["Attention matrix A (stored numbers)", "n²", "n²", String(exampleCost.attentionMatrixEntries)],
          ],
        },
        {
          type: "table",
          caption: `The same counts for one head at model-like sizes (illustrative: d_model = ${COST_D_MODEL}, dₖ = dᵥ = ${COST_D_K})`,
          columns: ["Sequence length n", "Projection multiplications", "Score + aggregation multiplications", "Attention matrix entries", "Size of the matrix if stored at 2 bytes per number"],
          rows: COST_LENGTHS.map((length) => {
            const cost = attentionCost(length, COST_D_MODEL, COST_D_K, COST_D_V);
            return [
              length.toLocaleString("en-US"),
              big(cost.projectionMultiplications),
              big(cost.attentionMultiplications),
              big(cost.attentionMatrixEntries),
              bytes(cost.attentionMatrixEntries * 2),
            ];
          }),
        },
        {
          type: "paragraph",
          text: `Doubling n doubles the projection count but quadruples the score and aggregation counts and the size of the attention matrix. Where the n² terms overtake the projections depends entirely on the dimensions chosen: it is at n = d_model·(2dₖ + dᵥ) / (dₖ + dᵥ). For this illustrative configuration only (one head, d_model = ${COST_D_MODEL}, dₖ = dᵥ = ${COST_D_K}, counting multiplications alone) that is n = ${crossover.toLocaleString("en-US")}; for the worked example's tiny dimensions it is n = ${n(exampleCrossover)}. It is not a general threshold, and it says nothing about runtime, which also depends on memory traffic and the hardware. What holds for any dimensions is the growth rate. That is why long contexts are expensive: Vaswani et al. list self-attention's cost per layer as O(n²·d) (Table 1), and a real model repeats it for every head, layer and sequence in the batch.`,
        },
        {
          type: "definitions",
          items: [
            {
              term: "FlashAttention",
              definition: "Computes exact attention without ever storing the full n × n matrix in GPU main memory: it works through Q, K and V in tiles held in fast on-chip memory and combines partial softmax results as it goes (Dao et al., 2022). The multiplications are still O(n²); the saving is in memory traffic and memory use.",
            },
            {
              term: "KV cache",
              definition: "When generating one token at a time, the keys and values of earlier tokens do not change, so they are stored and reused: Hugging Face's documentation describes a cache that stores “kv pairs derived from the attention layers of previously processed tokens”. Each new step computes only the new token's query, key and value. It is an inference optimization; the cache grows with the sequence length.",
            },
            {
              term: "Efficient attention",
              definition: "Sparse, local, linear and other variants change which pairs are compared or approximate the result, trading exactness or generality for lower cost. They are beyond this module.",
            },
          ],
        },
        {
          type: "callout",
          tone: "note",
          title: "This lesson's arithmetic versus production kernels",
          text: "lib/attention computes every matrix explicitly, in 64-bit numbers, so each one can be shown and tested. Production libraries fuse the steps, work in 16-bit or lower precision, never store A, and choose among several kernels (Hugging Face's attention interface lists eager, sdpa, flash_attention_2 and others). They compute the same function, up to floating-point rounding.",
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “FlashAttention makes attention linear in sequence length”",
          text: "FlashAttention computes exactly the same result with less memory traffic. The number of query–key comparisons is still n², so the compute still grows quadratically.",
        },
        {
          type: "check",
          questions: [
            {
              question: "If the sequence length doubles, what happens to the score and aggregation multiplication counts?",
              options: ["They quadruple", "They double", "They stay the same", "They grow eightfold"],
              answer: 0,
              explanation: "Both are proportional to n². The projection count, proportional to n, only doubles.",
            },
            {
              question: "What does a KV cache store?",
              options: [
                "The keys and values of tokens already processed, reused at every later generation step",
                "The attention weights of the previous sequence",
                "The model's projection matrices",
                "The softmax totals of every row",
              ],
              answer: 0,
              explanation: "Earlier tokens' keys and values do not change during generation, so they are computed once and reused.",
            },
          ],
        },
        {
          type: "list",
          items: [
            "Vaswani et al. (2017), “Attention Is All You Need”, §3.2 and Table 1: the definition of scaled dot-product attention, masking and complexity.",
            "Bahdanau, Cho and Bengio (2015), “Neural Machine Translation by Jointly Learning to Align and Translate”: attention before Transformers.",
            "Harvard NLP, “The Annotated Transformer” (v2022): a line-by-line implementation, including masks.",
            "Stanford CS231n (Spring 2026), Lecture 8, “Attention and Transformers”.",
            "PyTorch documentation: torch.nn.functional.scaled_dot_product_attention and torch.nn.MultiheadAttention.",
            "Hugging Face Transformers documentation: glossary (attention mask), attention interface, and KV cache.",
            "Dao et al. (2022), “FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness”.",
            "Jain and Wallace (2019), “Attention is not Explanation”; Wiegreffe and Pinter (2019), “Attention is not not Explanation”.",
            "Xiong et al. (2020), “On Layer Normalization in the Transformer Architecture”.",
          ],
        },
      ],
    },
  ],
  summary: [
    "Self-attention is the step in a Transformer block where positions exchange information; every other sub-layer acts on each position alone.",
    "Queries, keys and values are three separate learned projections of the same input rows: Q = XWq and K = XWk are [n, dₖ], V = XWv is [n, dᵥ].",
    "S = QKᵀ compares every query with every key; dividing by √dₖ keeps the scores' spread near 1 so softmax does not saturate.",
    "Softmax, applied to each query's row with the maximum subtracted first, turns scores into weights that are non-negative and sum to 1.",
    "Each output is a weighted average of the value vectors: O = AV, shape [n, dᵥ].",
    "Masks are applied before softmax: a causal mask blocks later keys, a padding mask blocks padding keys; this library flags fully masked rows instead of returning NaN.",
    "Without a mask or positional information attention ignores order; added positions enter through X, RoPE rotates Q and K.",
    "Scores and aggregation cost grow with n²; FlashAttention reduces memory traffic and the KV cache avoids recomputation, but attention stays quadratic.",
  ],
};
