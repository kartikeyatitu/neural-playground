/**
 * Everything the Multi-Head Attention lesson shows, computed when this module loads by the same
 * tested functions the lab and the course use (lib/attention, lib/positional). Only the inputs
 * (X and the weights in example-data.ts) are stored; they are hand-chosen 0/±1 matrices, not
 * trained parameters. Nothing below is typed in by hand.
 */
import { absoluteDifference, allMatricesEqual, headContributions, kvCacheValuesPerToken, productTerms, runningSums, signedAngle, weightEntropy } from "./derived";
import { MULTI_HEAD_CONFIG, MULTI_HEAD_TOKENS, MULTI_HEAD_WEIGHTS, MULTI_HEAD_X } from "./example-data";
import type { HeadAttentionData, MultiHeadFigure, RopeHeadData } from "./figure-types";
import type { TensorData } from "../lessons/types";
import { headWeights, multiHeadAttention, splitHeads, type MultiHeadResult } from "../../lib/attention/multi-head";
import { multiHeadAttentionCost, multiHeadParameterCount } from "../../lib/attention/multi-head-cost";
import { softmaxWorking } from "../../lib/attention/softmax";
import { applyRoPE, calculateAttentionScore, ropeAngles } from "../../lib/positional/rope";

// ── Labels ────────────────────────────────────────────────────────────────────
export const TOKENS: readonly string[] = [...MULTI_HEAD_TOKENS];
const labels = (prefix: string, count: number, start = 0) => Array.from({ length: count }, (_, i) => `${prefix}${start + i}`);
const tensor = (name: string, values: readonly (readonly number[])[], columnLabels: readonly string[], rowLabels: readonly string[] = TOKENS, digits = 2): TensorData => ({
  name,
  rowLabels,
  columnLabels,
  values,
  digits,
});

/** 0 decimals for a matrix of whole numbers, else 2. */
const digitsFor = (values: readonly (readonly number[])[]) => (values.every((row) => row.every(Number.isInteger)) ? 0 : 2);

// ── The worked example ────────────────────────────────────────────────────────
export const CONFIG = MULTI_HEAD_CONFIG;
export const RESULT = multiHeadAttention(MULTI_HEAD_X, MULTI_HEAD_WEIGHTS, CONFIG);
export const { dModel: D_MODEL, heads: HEADS, dK: D_K, dV: D_V } = RESULT.config;
export const N = MULTI_HEAD_X.length;

/** The same weights run as ONE head of width d_k = 8: its scores are the two heads' scores added. */
export const WIDE = multiHeadAttention(MULTI_HEAD_X, MULTI_HEAD_WEIGHTS, { dModel: D_MODEL, heads: 1 });

export const CAUSAL = multiHeadAttention(MULTI_HEAD_X, MULTI_HEAD_WEIGHTS, CONFIG, { causal: true });
/** t₂ is padding (right padding). */
export const PADDED = multiHeadAttention(MULTI_HEAD_X, MULTI_HEAD_WEIGHTS, CONFIG, { keyPadding: [true, true, false] });
/** t₀ is padding (left padding) and the mask is causal, so t₀ may attend to nothing. */
export const CAUSAL_LEFT_PADDED = multiHeadAttention(MULTI_HEAD_X, MULTI_HEAD_WEIGHTS, CONFIG, { causal: true, keyPadding: [false, true, true] });
export const ROPE = multiHeadAttention(MULTI_HEAD_X, MULTI_HEAD_WEIGHTS, CONFIG, { position: { method: "rope" } });

export function headData(result: MultiHeadResult): HeadAttentionData[] {
  return result.heads.map((head) => ({
    scaledScores: head.scaledScores,
    weights: head.weights,
    exponentials: head.maskedScores.map((row, i) => (head.fullyMaskedRows[i] ? row.map(() => 0) : softmaxWorking(row).exponentials)),
    entropy: head.weights.map((row) => weightEntropy(row)),
    scale: head.scale,
  }));
}
export const HEAD_DATA = headData(RESULT);

function headAt(index: number): MultiHeadResult["heads"][number] {
  const head = RESULT.heads[index];
  if (!head) throw new Error(`The worked example has no head ${index + 1}.`);
  return head;
}
export const H1 = headAt(0);
export const H2 = headAt(1);

// ── Figures ───────────────────────────────────────────────────────────────────
const packedColumns = labels("d", D_MODEL);
const headColumns = labels("d", D_K);
const concatColumns = [...labels("a", D_V), ...labels("b", D_V)];
const outputColumns = labels("o", D_MODEL);
const featureRows = labels("x", D_MODEL);

export const FIG_HERO: MultiHeadFigure = {
  kind: "hero",
  caption: "Multi-head attention at a glance: the same tokens, two heads, two different attention patterns, one combined output",
  tokens: TOKENS,
  heads: RESULT.heads.map((h) => h.weights),
  note: "The two heat maps are the worked example's real weights (computed by multiHeadAttention). Every figure below unpacks one part of this picture.",
};

export const FIG_ARCHITECTURE: MultiHeadFigure = {
  kind: "architecture",
  caption: "One head computes one attention pattern; h heads compute h patterns in parallel and W^O combines them",
  heads: 4,
  note: "Drawn with 4 heads to show the structure; the worked example uses 2. Shapes use the colours of the dimension legend in §04.",
};

export const FIG_ONE_VERSUS_MANY: MultiHeadFigure = {
  kind: "oneVersusMany",
  caption: "The same weights as one wide head (d_k = 8) and as two narrow heads (d_k = 4)",
  tokens: TOKENS,
  singleScores: WIDE.heads[0]?.scores ?? [],
  singleScale: WIDE.heads[0]?.scale ?? 0,
  single: WIDE.heads[0]?.weights ?? [],
  headScores: RESULT.heads.map((h) => h.scores),
  headScale: H1.scale,
  heads: RESULT.heads.map((h) => h.weights),
  note: "Computed by multiHeadAttention with h = 1 and h = 2 on identical inputs and weights. S = S_1 + S_2 holds here because the wide head uses exactly the two heads' packed weights side by side; it is a property of this controlled comparison, not of trained models with independently learned heads. The weights are hand-chosen for teaching, not trained.",
};

export const FIG_PARALLEL: MultiHeadFigure = {
  kind: "parallel",
  caption: "Every head runs the same attention steps at the same time on its own tensors, then the outputs are joined",
  tokens: TOKENS,
  heads: RESULT.heads.map((h) => ({ query: h.query, key: h.key, value: h.value, scores: h.scaledScores, weights: h.weights, output: h.output })),
  concatenated: RESULT.concatenated,
  output: RESULT.output,
  stages: [
    { label: "Project", detail: "each head forms its own Q_i, K_i and V_i from the same X" },
    { label: "Scores", detail: "each head compares its queries with its keys: S_i = Q_i·K_i^T × 1/√d_k" },
    { label: "Softmax", detail: "each head turns every row of its scores into weights that sum to 1" },
    { label: "A_i·V_i", detail: "each head mixes its own values into its output head_i" },
    { label: "Concat", detail: "the head outputs move side by side into one [n × h·d_v] matrix" },
    { label: "· W^O", detail: "one learned matrix mixes the heads back to width d_model" },
  ],
  note: "Every small grid is a real tensor from the worked example (darker = larger). No head waits for another, which is why GPUs run the heads as one batched operation.",
};

export const FIG_HEATMAPS: MultiHeadFigure = {
  kind: "headHeatmaps",
  caption: "Two heads, two attention patterns, from the same three tokens",
  tokens: TOKENS,
  heads: HEAD_DATA,
  note: "Each row is one query's weights and sums to 1. The difference between the heads comes from their different projection weights, which here were chosen by hand.",
};

export const FIG_ARCS: MultiHeadFigure = {
  kind: "arcs",
  caption: "Token-to-token connections in each head: thicker arcs carry more weight",
  tokens: TOKENS,
  heads: HEAD_DATA,
  note: "Head 1's arcs are drawn above the tokens and head 2's below; a small loop is a token attending to itself.",
};

export const FIG_DIMENSIONS: MultiHeadFigure = {
  kind: "dimensions",
  caption: "Choose d_model and h: the library computes d_k = d_v = d_model / h, or explains why it cannot",
  modelSizes: [8, 12, 64, 512],
  headCounts: [1, 2, 3, 4, 8, 16],
  sequenceLength: N,
  note: "Calls `validateMultiHeadConfig` from lib/attention. Real models can also choose d_k and d_v directly; the library accepts that too, as long as the weight shapes match.",
};

export const FIG_SHAPE_FLOW: MultiHeadFigure = {
  kind: "shapeFlow",
  caption: "Every tensor's shape through one multi-head attention layer (worked example)",
  sequenceLength: N,
  dModel: D_MODEL,
  heads: HEADS,
  dK: D_K,
  dV: D_V,
  note: "A batch adds one more leading dimension, [batch × …], to every tensor; the per-sequence shapes are unchanged.",
};

const projectionsFor = (head: number) => {
  const w = headWeights(MULTI_HEAD_WEIGHTS, CONFIG, head);
  const result = RESULT.heads[head];
  const sub = head + 1;
  const columns = labels("d", D_K);
  return {
    wq: tensor(`Wq_${sub}`, w.wq, columns, featureRows, 0),
    wk: tensor(`Wk_${sub}`, w.wk, columns, featureRows, 0),
    wv: tensor(`Wv_${sub}`, w.wv, columns, featureRows, 0),
    query: tensor(`Q_${sub}`, result?.query ?? [], columns, TOKENS, 0),
    key: tensor(`K_${sub}`, result?.key ?? [], columns, TOKENS, 0),
    value: tensor(`V_${sub}`, result?.value ?? [], columns, TOKENS, 0),
  };
};

export const FIG_HEAD_PROJECTIONS: MultiHeadFigure = {
  kind: "headProjections",
  caption: "One token's vector flowing through a head's own Wq_i, Wk_i and Wv_i",
  input: tensor("X", RESULT.input, packedColumns, TOKENS, 0),
  heads: [projectionsFor(0), projectionsFor(1)],
  note: "Wq_i, Wk_i, Wv_i are cut from the packed matrices with `headWeights`; Q_i, K_i, V_i come from `multiHeadAttention`. Both agree (tested). Open “All matrices” for every number.",
};

const WK1 = headWeights(MULTI_HEAD_WEIGHTS, CONFIG, 0).wk;
function firstNonZero(matrix: readonly (readonly number[])[]): readonly [number, number] {
  for (const [i, row] of matrix.entries()) {
    const j = row.findIndex((v) => v !== 0);
    if (j >= 0) return [i, j];
  }
  return [0, 0];
}
export const FIG_MATMUL: MultiHeadFigure = {
  kind: "matmulSteps",
  caption: "K₁ = X · Wk₁, one multiplication at a time",
  left: tensor("X", RESULT.input, packedColumns, TOKENS, 0),
  right: tensor("Wk_1", WK1, headColumns, featureRows, 0),
  result: tensor("K_1", H1.key, headColumns, TOKENS, 0),
  terms: productTerms(RESULT.input, WK1),
  partialSums: productTerms(RESULT.input, WK1).map((row) => row.map((terms) => runningSums(terms))),
  // Start on the first non-zero entry, so the first walk-through adds something up.
  initialCell: firstNonZero(H1.key),
  note: "Each entry is a dot product of one row of X (8 numbers) with one column of Wk_1 (8 numbers): 8 multiplications, then a sum. The products come from `productTerms`, the running sum from `runningSums`, and the final value from the library's projection.",
};

export const FIG_PACKED_WEIGHTS: MultiHeadFigure = {
  kind: "packedWeights",
  caption: "The packed Wk [d_model × h·d_k]: one block of columns per head",
  weight: tensor("Wk", MULTI_HEAD_WEIGHTS.wk, packedColumns, featureRows, 0),
  heads: HEADS,
  outputName: "K",
  note: "PyTorch's `nn.MultiheadAttention` stores the Q, K and V projections stacked in one `in_proj_weight` of shape `(3·embed_dim, embed_dim)` and computes x·W^T; the layout here, [d_in × d_out] with x·W, is its transpose. The idea is the same.",
};

export const FIG_SPLIT: MultiHeadFigure = {
  kind: "split",
  caption: "Splitting the packed keys X·Wk [3 × 8] into K₁ and K₂ [3 × 4]",
  packed: tensor("K (packed)", RESULT.projected.key, packedColumns, TOKENS, 0),
  parts: splitHeads(RESULT.projected.key, HEADS).map((part, h) => tensor(`K_${h + 1}`, part, labels("d", D_K, h * D_K), TOKENS, 0)),
  note: "`splitHeads` only selects columns: no number is added, multiplied or changed. The Annotated Transformer does the same with `view(…, h, d_k)` followed by `transpose(1, 2)`.",
};

const headStages = (head: number) => {
  const h = RESULT.heads[head];
  const sub = head + 1;
  return {
    stages: [
      { label: "Scores", detail: `S_${sub} = Q_${sub}·K_${sub}^T, one score per query and key`, tensor: tensor(`S_${sub}`, h?.scores ?? [], TOKENS, TOKENS, digitsFor(h?.scores ?? [])) },
      { label: "Scale", detail: `multiply by 1/√d_k = ${h?.scale ?? 0}`, tensor: tensor(`S_${sub} × ${h?.scale ?? 0}`, h?.scaledScores ?? [], TOKENS, TOKENS, digitsFor(h?.scaledScores ?? [])) },
      { label: "Softmax", detail: "each row becomes weights that sum to 1", tensor: tensor(`A_${sub}`, h?.weights ?? [], TOKENS, TOKENS, 3) },
      { label: "Output", detail: `head_${sub} = A_${sub}·V_${sub}, one output row per token`, tensor: tensor(`head_${sub}`, h?.output ?? [], labels("d", D_V), TOKENS, 3) },
    ],
  };
};

export const FIG_HEAD_PIPELINE: MultiHeadFigure = {
  kind: "headPipeline",
  caption: "One head's scaled dot-product attention, step by step",
  heads: [headStages(0), headStages(1)],
  note: "Each head is exactly the single-head `scaledDotProductAttention` from Module 04, run on that head's slices.",
};

export const FIG_HEAD_SOFTMAX: MultiHeadFigure = {
  kind: "headSoftmax",
  caption: "The same query, two softmaxes: each head normalises its own scores",
  tokens: TOKENS,
  heads: HEAD_DATA,
  note: "The column e^(s − max) is the numerically stable softmax numerator from `softmaxWorking`: subtracting the row maximum changes nothing in the result but keeps every exponential at most 1.",
};

export const FIG_HEAD_COMPARE: MultiHeadFigure = {
  kind: "headCompare",
  caption: "How focused is each head, and where do the two heads disagree?",
  tokens: TOKENS,
  heads: HEAD_DATA,
  difference: absoluteDifference(H1.weights, H2.weights),
  maxEntropy: Math.log2(N),
  note: "Entropy and |A_1 − A_2| describe these weights only: how spread out they are and where the heads disagree. They do not say which head matters more, or what a head ‘means’.",
};

export const FIG_CONCAT: MultiHeadFigure = {
  kind: "concat",
  caption: "Concat(head₁, head₂): [3 × 4] and [3 × 4] become [3 × 8]",
  parts: RESULT.heads.map((h, i) => tensor(`head_${i + 1}`, h.output, labels(i === 0 ? "a" : "b", D_V), TOKENS, 3)),
  result: tensor("Concat", RESULT.concatenated, concatColumns, TOKENS, 3),
  note: "`concatenateHeads` is the exact inverse of `splitHeads` (tested): it only rearranges values. Columns a0–a3 come from head 1, b0–b3 from head 2.",
};

export const FIG_MIXING: MultiHeadFigure = {
  kind: "mixing",
  caption: "W^O mixes the heads: every output feature is a weighted sum over all concatenated features",
  concatenated: tensor("Concat", RESULT.concatenated, concatColumns, TOKENS, 3),
  wo: tensor("W^O", MULTI_HEAD_WEIGHTS.wo, outputColumns, concatColumns, 0),
  output: tensor("Output", RESULT.output, outputColumns, TOKENS, 3),
  terms: productTerms(RESULT.concatenated, MULTI_HEAD_WEIGHTS.wo),
  dV: D_V,
  note: "In this example W^O was chosen so that o0–o3 are head_1 + head_2 and o4–o7 are head_1 − head_2. A trained W^O is a dense matrix of learned values.",
};

const MIXING_TERMS = productTerms(RESULT.concatenated, MULTI_HEAD_WEIGHTS.wo);
export const FIG_MIXING_COMPARE: MultiHeadFigure = {
  kind: "mixingCompare",
  caption: "Before and after W^O: which head each feature's value comes from",
  tokens: TOKENS,
  concatenated: tensor("Concat", RESULT.concatenated, concatColumns, TOKENS, 3),
  output: tensor("Concat · W^O", RESULT.output, outputColumns, TOKENS, 3),
  contributions: MIXING_TERMS.map((row) => row.map((terms) => headContributions(terms, D_V))),
  dV: D_V,
  note: "Each head's contribution is the sum of its block of terms concat[r] · W^O[r][j] (headContributions); the contributions add up exactly to the output value.",
};

const IDENTICAL_REMARK =
  "Both heads show the same weights in this variant. That is a coincidence of this hand-made example, not an effect of masking: with t₀ blocked, t₁ may attend only to itself (weight 1 in any head), and the two scores t₂ may still use happen to be equal in both heads. Compare the causal variant, where the heads differ.";
const maskVariant = (label: string, result: MultiHeadResult) => {
  const identicalAcrossHeads = allMatricesEqual(result.heads.map((h) => h.weights));
  return {
    label,
    allowed: result.heads[0]?.allowed ?? [],
    heads: result.heads.map((h) => h.weights),
    fullyMaskedRows: result.fullyMaskedRows,
    identicalAcrossHeads,
    // Only said when the library's numbers show it, and only for a variant with a fully masked row, where the explanation above applies.
    ...(identicalAcrossHeads && result.fullyMaskedRows.some(Boolean) ? { remark: IDENTICAL_REMARK } : {}),
  };
};

export const FIG_MASKS: MultiHeadFigure = {
  kind: "masks",
  caption: "One mask, applied identically in every head",
  tokens: TOKENS,
  variants: [
    maskVariant("none", RESULT),
    maskVariant("causal", CAUSAL),
    maskVariant("padding (t₂ is padding)", PADDED),
    maskVariant("causal + left padding (t₀)", CAUSAL_LEFT_PADDED),
  ],
  note: "Every variant is a separate `multiHeadAttention` call. In the last one t₀ is padding and the mask is causal, so query t₀ may attend to nothing: its weights and outputs are all 0 in every head, and it is flagged.",
};

export const FIG_POSITION_PATHS: MultiHeadFigure = {
  kind: "positionPaths",
  caption: "Where position enters a multi-head layer",
  heads: HEADS,
  note: "Exactly one method is used at a time, so position is never applied twice (`multiHeadAttention` takes a single `PositionOption`).",
};

const ROPE_POSITIONS = 8;
const ROPE_QUERY = 0;
const ROPE_KEY = 1;
const ropeHead = (head: number): RopeHeadData => {
  const h = ROPE.heads[head];
  const query = h?.query[ROPE_QUERY] ?? [];
  const key = h?.key[ROPE_KEY] ?? [];
  const rotatedQueries = Array.from({ length: ROPE_POSITIONS }, (_, m) => applyRoPE(query, m));
  const rotatedKeys = Array.from({ length: ROPE_POSITIONS }, (_, p) => applyRoPE(key, p));
  return {
    queryName: `Q_${head + 1}[${TOKENS[ROPE_QUERY]}]`,
    keyName: `K_${head + 1}[${TOKENS[ROPE_KEY]}]`,
    query,
    key,
    rotatedQueries,
    rotatedKeys,
    scores: rotatedQueries.map((q) => rotatedKeys.map((k) => calculateAttentionScore(q, k))),
    unrotatedScore: calculateAttentionScore(query, key),
    pairAngles: rotatedQueries.map((q) =>
      rotatedKeys.map((k) => Array.from({ length: q.length / 2 }, (_, p) => signedAngle([q[2 * p] ?? 0, q[2 * p + 1] ?? 0], [k[2 * p] ?? 0, k[2 * p + 1] ?? 0]))),
    ),
  };
};
export const FIG_ROPE: MultiHeadFigure = {
  kind: "rope",
  caption: `RoPE inside a head: ${TOKENS[ROPE_QUERY]}'s query and ${TOKENS[ROPE_KEY]}'s key rotated for their positions; shifting both keeps their dot product`,
  heads: [ropeHead(0), ropeHead(1)],
  positions: ROPE_POSITIONS,
  angles: Array.from({ length: ROPE_POSITIONS }, (_, position) => ropeAngles(position, D_K)),
  queryToken: TOKENS[ROPE_QUERY] ?? "t₀",
  keyToken: TOKENS[ROPE_KEY] ?? "t₁",
  note: "Rotations from applyRoPE (Module 03): base 10 000, adjacent pairs, the standard formulation. The query and key vectors are held fixed while their positions change, so every score on one diagonal of the grid (same offset n − m) is equal. In a real model the vectors themselves also depend on the tokens.",
};

const PARAM_D_MODEL = 512;
const PARAM_N = 1024;
export const FIG_PARAMETERS: MultiHeadFigure = {
  kind: "parameters",
  caption: `More heads, same parameters: d_model = ${PARAM_D_MODEL}, d_k = d_v = d_model / h`,
  dModel: PARAM_D_MODEL,
  sequenceLength: PARAM_N,
  rows: [1, 2, 4, 8, 16, 32].map((heads) => {
    const cost = multiHeadAttentionCost(PARAM_N, { dModel: PARAM_D_MODEL, heads });
    return {
      heads,
      dK: cost.config.dK,
      parameters: multiHeadParameterCount({ dModel: PARAM_D_MODEL, heads }).total,
      multiplications: cost.totalMultiplications,
      attentionEntries: cost.attentionMatrixEntries,
    };
  }),
  note: "From `multiHeadParameterCount` (biases included, as in PyTorch's default) and `multiHeadAttentionCost` (multiplications only: no additions, softmax or memory traffic).",
};

const COST_HEADS = 8;
const BYTES = 2;
export const FIG_COST: MultiHeadFigure = {
  kind: "cost",
  caption: `Where the work goes as sequences get longer (d_model = ${PARAM_D_MODEL}, h = ${COST_HEADS})`,
  dModel: PARAM_D_MODEL,
  heads: COST_HEADS,
  bytesPerNumber: BYTES,
  rows: [128, 512, 2048, 8192, 32768].map((sequenceLength) => {
    const cost = multiHeadAttentionCost(sequenceLength, { dModel: PARAM_D_MODEL, heads: COST_HEADS });
    return {
      sequenceLength,
      projection: cost.projectionMultiplications,
      attention: cost.attentionMultiplications,
      output: cost.outputProjectionMultiplications,
      total: cost.totalMultiplications,
      attentionEntries: cost.attentionMatrixEntries,
      attentionBytes: cost.attentionMatrixEntries * BYTES,
    };
  }),
  note: "2 bytes per number is a 16-bit format such as bfloat16. Fused kernels such as FlashAttention never store the full n × n matrices; the multiplications remain.",
};

export const FIG_BLOCK: MultiHeadFigure = {
  kind: "block",
  caption: "Multi-head attention inside a Transformer block, with its residual paths, and a zoom into the layer",
  heads: HEADS,
  note: "Post-LN is the original arrangement: Vaswani et al. write each sub-layer as LayerNorm(x + Sublayer(x)). Pre-LN, x + Sublayer(LayerNorm(x)), is used by many later models (Xiong et al., 2020). Attention sits in the same place in both.",
};

const KV_QUERY_HEADS = 8;
const KV_D_K = 64;
export const FIG_KV: MultiHeadFigure = {
  kind: "kvSharing",
  caption: "Multi-head, grouped-query and multi-query attention: how many key/value heads the query heads share",
  queryHeads: KV_QUERY_HEADS,
  dK: KV_D_K,
  options: [
    { kvHeads: 8, label: "MHA: 8 K/V heads" },
    { kvHeads: 4, label: "GQA: 4 groups" },
    { kvHeads: 2, label: "GQA: 2 groups" },
    { kvHeads: 1, label: "MQA: 1 K/V head" },
  ].map((option) => ({ ...option, cacheValuesPerToken: kvCacheValuesPerToken(KV_QUERY_HEADS, option.kvHeads, KV_D_K) })),
  note: "Every query head keeps its own queries; only keys and values are shared. Cache sizes from `kvCacheValuesPerToken`, for one layer and one token.",
};
