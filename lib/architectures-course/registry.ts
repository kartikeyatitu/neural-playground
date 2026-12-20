/**
 * Everything that runs in the Transformer Architectures Implement lessons: reference tests of the
 * lib/architectures functions, a runner per lesson for typed token sequences, and the "find the
 * correct implementation" exercises. The model is synthetic (content/transformer-architectures/
 * model-data.ts): its predictions carry no meaning, only its shapes and dependencies do.
 */
import { BOS, CONFIG, EMBEDDINGS, EXAMPLE_SOURCE, EXAMPLE_SOURCE_REAL, EXAMPLE_TARGET, MODEL, PAD, VOCABULARY, buildModel, ids } from "../../content/transformer-architectures/model-data";
import { AttentionError } from "../attention/errors";
import { linearProjection } from "../attention/projection";
import { scaledDotProductAttention } from "../attention/scaled-dot-product";
import { softmax } from "../attention/softmax";
import { flags, matrix, num, parseWhole, row, shape, type Parsed } from "../attention-course/runtime";
import type { CandidateExercise, CourseTest, RunnerOutput, RunnerSpec } from "../course/course-tests";
import { createPositionalEncodingMatrix } from "../positional/sinusoidal";
import { layerNorm } from "../transformer/layers";
import { transformerBlock } from "../transformer/block";
import { architectureParameterCount, type ArchitectureConfig, type ArchitectureKind } from "../architectures/cost";
import {
  crossAttention,
  crossMask,
  decoderLayer,
  decoderMask,
  decoderOnlyForward,
  describeModel,
  embedTokens,
  encoderDecoderForward,
  encoderForward,
  encoderMask,
  vocabularyProjection,
  type ArchitectureModel,
} from "../architectures/architectures";
import {
  crossHeadV1,
  crossHeadV2,
  crossHeadV3,
  decoderLayerParamsV1,
  decoderLayerParamsV2,
  decoderLayerParamsV3,
  decoderLayerV1,
  decoderLayerV2,
  decoderLayerV3,
  decoderMaskV1,
  decoderMaskV2,
  decoderMaskV3,
  decoderOnlyV1,
  decoderOnlyV2,
  decoderOnlyV3,
  embedV1,
  embedV2,
  embedV3,
  encoderDecoderV1,
  encoderDecoderV2,
  encoderDecoderV3,
  encoderMaskV1,
  encoderMaskV2,
  encoderMaskV3,
  encoderStackV1,
  encoderStackV2,
  encoderStackV3,
  predictNextV1,
  predictNextV2,
  predictNextV3,
} from "./candidates";

export const TA_COURSE_LESSON_IDS = ["configuration", "encoder-masks", "causal-masks", "cross-attention", "encoder-stack", "decoder-only", "decoder-layer", "encoder-decoder", "vocabulary-head", "testing"] as const;
export type TaCourseLessonId = (typeof TA_COURSE_LESSON_IDS)[number];

type Rows = readonly (readonly number[])[];
const SRC = ids(EXAMPLE_SOURCE);
const REAL = EXAMPLE_SOURCE_REAL;
const TGT = ids(EXAMPLE_TARGET);
const ALL4 = [true, true, true, true];
const close = (a: Rows, b: Rows, tolerance = 1e-12) => a.length === b.length && a.every((r, i) => r.length === (b[i]?.length ?? -1) && r.every((v, j) => Math.abs(v - (b[i]?.[j] ?? Number.NaN)) < tolerance));
const dims = (m: readonly (readonly unknown[])[]) => [m.length, m[0]?.length ?? 0];
const DECODER_LAYER = MODEL.decoder[0];
const DECODER_ONLY_BLOCK = MODEL.decoderOnly[0];
const ENCODER_BLOCK = MODEL.encoder[0];
if (!DECODER_LAYER || !DECODER_ONLY_BLOCK || !ENCODER_BLOCK) throw new Error("The lesson model needs at least one layer of each kind.");
const CROSS_W = DECODER_LAYER.crossAttention.weights;
const D = embedTokens(TGT, EMBEDDINGS);
const MEMORY = encoderForward(SRC, REAL, MODEL).output;
const LAYER = decoderLayer(D, MEMORY, DECODER_LAYER, "pre", { self: decoderMask(ALL4), cross: crossMask(4, REAL) });
const ENC_DEC = encoderDecoderForward(SRC, REAL, TGT, MODEL);
const DEC_ONLY = decoderOnlyForward(TGT, MODEL);
const argmax = (values: readonly number[]) => values.indexOf(Math.max(...values));
const GPT2: ArchitectureConfig = { dModel: 768, heads: 12, dFf: 3072, ffn: "standard", norm: "layer", vocabSize: 50257, encoderLayers: 0, decoderLayers: 12, tiedEmbeddings: true };
const TINY: ArchitectureConfig = { dModel: 8, heads: 2, dFf: 16, ffn: "standard", norm: "layer", vocabSize: 12, encoderLayers: 2, decoderLayers: 2, tiedEmbeddings: true };
const withEncoderWidth = (dModel: number): ArchitectureModel => ({ ...MODEL, encoder: [{ ...ENCODER_BLOCK, attention: { ...ENCODER_BLOCK.attention, config: { dModel, heads: 2 } } }] });
const pe0 = createPositionalEncodingMatrix(1, 8)[0] ?? [];

export const TA_COURSE_TESTS: Readonly<Record<TaCourseLessonId, readonly CourseTest[]>> = {
  configuration: [
    { call: "describeModel(MODEL)", expected: { kind: "value", value: { dModel: 8, vocabSize: 12, heads: 2, encoderLayers: 2, decoderOnlyLayers: 2, decoderLayers: 2, tied: true } }, why: "12 × 8 embeddings, 2 heads, two layers of each kind, LM head tied to the embeddings.", run: () => describeModel(MODEL) },
    { call: "embedTokens([3], EMBEDDINGS)[0]", expected: { kind: "value", value: (EMBEDDINGS.table[3] ?? []).map((v, j) => v + (pe0[j] ?? 0)) }, why: "Row 3 (“the”) of the table plus the sinusoidal vector of position 0, [0, 1, 0, 1, …].", run: () => embedTokens([3], EMBEDDINGS)[0] },
    { call: "shape of embedTokens(<bos> a cat sat)", expected: { kind: "value", value: [4, 8] }, why: "One d_model row per token.", run: () => dims(embedTokens(TGT, EMBEDDINGS)) },
    { call: "the same word at two positions", expected: { kind: "value", value: true }, why: "Positions are added, so “the” at 0 and at 4 are different vectors.", run: () => { const x = embedTokens(ids(["the", "cat", "sat", "on", "the"]), EMBEDDINGS); return JSON.stringify(x[0]) !== JSON.stringify(x[4]); } },
    { call: "describeModel with an untied [8 × 12] head", expected: { kind: "value", value: false }, why: "An explicit output matrix of the right shape: not tied.", run: () => describeModel({ ...MODEL, outputWeights: Array.from({ length: 8 }, () => Array.from({ length: 12 }, () => 0)) }).tied },
    { call: "describeModel(encoder block with d_model 4)", expected: { kind: "throws", problem: "shape-mismatch" }, why: "Every block must use the embeddings' width.", run: () => describeModel(withEncoderWidth(4)) },
    { call: "describeModel(LM head [8 × 3])", expected: { kind: "throws", problem: "shape-mismatch" }, why: "The head must map d_model to V = 12 logits.", run: () => describeModel({ ...MODEL, outputWeights: Array.from({ length: 8 }, () => [0, 0, 0]) }) },
    { call: "embedTokens([12], EMBEDDINGS)", expected: { kind: "throws", problem: "shape-mismatch" }, why: "Ids run from 0 to 11.", run: () => embedTokens([12], EMBEDDINGS) },
    { call: "embedTokens([], EMBEDDINGS)", expected: { kind: "throws", problem: "too-long" }, why: "A sequence needs at least one position.", run: () => embedTokens([], EMBEDDINGS) },
  ],
  "encoder-masks": [
    { call: "encoderMask([true, true, false])", expected: { kind: "value", value: [[true, true, false], [true, true, false], [true, true, false]] }, why: "Every query sees every real key; the padded key column is blocked.", run: () => encoderMask([true, true, false]) },
    { call: "encoderMask([true, true, true])", expected: { kind: "value", value: [[true, true, true], [true, true, true], [true, true, true]] }, why: "No padding: fully bidirectional.", run: () => encoderMask([true, true, true]) },
    { call: "encoderMask([false, true])", expected: { kind: "value", value: [[false, true], [false, true]] }, why: "The mask blocks padded KEYS; a padded query still has a row (its output is ignored).", run: () => encoderMask([false, true]) },
    { call: "first encoder block: weight on the padded token", expected: { kind: "value", value: [0, 0, 0, 0, 0, 0, 0] }, why: "Column 6 (<pad>) gets exactly 0 in every row.", run: () => encoderForward(SRC, REAL, MODEL).blocks[0]?.attention.heads[0]?.weights.map((r) => r[6]) },
    { call: "the first token attends to a later token", expected: { kind: "value", value: true }, why: "Bidirectional: “the₀” sees “mat₅”.", run: () => (encoderForward(SRC, REAL, MODEL).blocks[0]?.attention.heads[0]?.weights[0]?.[5] ?? 0) > 0 },
    { call: "what is written at a padded position", expected: { kind: "value", value: true }, why: "Changing the token under <pad> changes no real output.", run: () => close(encoderForward(ids(["the", "cat", "<pad>"]), [true, true, false], MODEL).output.slice(0, 2), encoderForward(ids(["the", "cat", "dog"]), [true, true, false], MODEL).output.slice(0, 2)) },
    { call: "encoderMask([])", expected: { kind: "throws", problem: "too-long" }, why: "No positions.", run: () => encoderMask([]) },
    { call: "encoderForward(SRC, [true], MODEL)", expected: { kind: "throws", problem: "invalid-mask" }, why: "One padding flag per token.", run: () => encoderForward(SRC, [true], MODEL) },
  ],
  "causal-masks": [
    { call: "decoderMask([true, true, true])", expected: { kind: "value", value: [[true, false, false], [true, true, false], [true, true, true]] }, why: "Lower triangle with the diagonal: j ≤ i.", run: () => decoderMask([true, true, true]) },
    { call: "decoderMask([true, true, false])", expected: { kind: "value", value: [[true, false, false], [true, true, false], [true, true, false]] }, why: "Causal AND not padding.", run: () => decoderMask([true, true, false]) },
    { call: "allowed pairs for n = 4", expected: { kind: "value", value: 10 }, why: "1 + 2 + 3 + 4 = n(n + 1)/2.", run: () => decoderMask(ALL4).flat().filter(Boolean).length },
    { call: "decoder-only block 1, head 1, row 0", expected: { kind: "value", value: [1, 0, 0, 0] }, why: "<bos> can only attend to itself.", run: () => DEC_ONLY.blocks[0]?.attention.heads[0]?.weights[0] },
    { call: "changing the last token leaves earlier logits", expected: { kind: "value", value: true }, why: "Causal isolation: positions 0–2 cannot see position 3.", run: () => close(decoderOnlyForward(ids(["<bos>", "a", "cat", "ran"]), MODEL).logits.slice(0, 3), DEC_ONLY.logits.slice(0, 3)) },
    { call: "…but changes the last logits", expected: { kind: "value", value: true }, why: "Position 3 sees its own token.", run: () => !close(decoderOnlyForward(ids(["<bos>", "a", "cat", "ran"]), MODEL).logits.slice(3), DEC_ONLY.logits.slice(3)) },
    { call: "decoderMask([])", expected: { kind: "throws", problem: "too-long" }, why: "No positions.", run: () => decoderMask([]) },
    { call: "decoderMask(513 flags)", expected: { kind: "throws", problem: "too-long" }, why: "This library stops at 512 positions.", run: () => decoderMask(Array.from({ length: 513 }, () => true)) },
    { call: "decoderOnlyForward([99], MODEL)", expected: { kind: "throws", problem: "shape-mismatch" }, why: "Id 99 is not in the vocabulary.", run: () => decoderOnlyForward([99], MODEL) },
  ],
  "cross-attention": [
    { call: "crossAttention(D[4], E[7], …).heads[0].weights shape", expected: { kind: "value", value: [4, 7] }, why: "One row per TARGET token, one column per SOURCE token.", run: () => dims(crossAttention(D, MEMORY, CROSS_W, CONFIG, crossMask(4, REAL)).heads[0]?.weights ?? []) },
    { call: "weight on the padded source token", expected: { kind: "value", value: true }, why: "crossMask blocks column 6 in every row and head.", run: () => crossAttention(D, MEMORY, CROSS_W, CONFIG, crossMask(4, REAL)).heads.every((h) => h.weights.every((r) => r[6] === 0)) },
    { call: "query = D · W_Q", expected: { kind: "value", value: linearProjection(D, CROSS_W.wq) }, why: "Queries come from the decoder.", run: () => crossAttention(D, MEMORY, CROSS_W, CONFIG).query },
    { call: "key = E · W_K", expected: { kind: "value", value: linearProjection(MEMORY, CROSS_W.wk) }, why: "Keys (and values) come from the encoder.", run: () => crossAttention(D, MEMORY, CROSS_W, CONFIG).key },
    { call: "output shape", expected: { kind: "value", value: [4, 8] }, why: "[n_target × d_model]: the decoder's stream width.", run: () => dims(crossAttention(D, MEMORY, CROSS_W, CONFIG).output) },
    { call: "crossMask(2, [true, false, true])", expected: { kind: "value", value: [[true, false, true], [true, false, true]] }, why: "[n_target × n_source]; no causal part — the whole source is known.", run: () => crossMask(2, [true, false, true]) },
    { call: "a source of one token", expected: { kind: "value", value: [[1], [1], [1], [1]] }, why: "Softmax over one key is 1.", run: () => crossAttention(D, MEMORY.slice(0, 1), CROSS_W, CONFIG).heads[0]?.weights },
    { call: "crossAttention([[1, 2]], E, …)", expected: { kind: "throws", problem: "shape-mismatch" }, why: "Decoder states must have d_model = 8 values.", run: () => crossAttention([[1, 2]], MEMORY, CROSS_W, CONFIG) },
    { call: "crossAttention(D, E, …, mask [4 × 4])", expected: { kind: "throws", problem: "invalid-mask" }, why: "The mask must be [n_target × n_source] = [4 × 7].", run: () => crossAttention(D, MEMORY, CROSS_W, CONFIG, decoderMask(ALL4)) },
  ],
  "encoder-stack": [
    { call: "encoderForward(SRC, REAL, MODEL).output shape", expected: { kind: "value", value: [7, 8] }, why: "One contextual vector per source token.", run: () => dims(encoderForward(SRC, REAL, MODEL).output) },
    { call: "number of block outputs", expected: { kind: "value", value: 2 }, why: "Two encoder blocks.", run: () => encoderForward(SRC, REAL, MODEL).layers.length },
    { call: "block 1 = transformerBlock(input, …, { mask })", expected: { kind: "value", value: true }, why: "The first block reads the embeddings with the padding mask.", run: () => { const r = encoderForward(SRC, REAL, MODEL); return close(r.layers[0] ?? [], transformerBlock(r.input, ENCODER_BLOCK, "pre", { mask: encoderMask(REAL) }).output); } },
    { call: "output = LayerNorm(block 2) (Pre-LN)", expected: { kind: "value", value: true }, why: "A Pre-LN stack ends with a final norm.", run: () => { const r = encoderForward(SRC, REAL, MODEL); return close(r.output, layerNorm(r.layers[1] ?? []).output); } },
    { call: "the mask used", expected: { kind: "value", value: encoderMask(REAL) }, why: "Bidirectional over real tokens.", run: () => encoderForward(SRC, REAL, MODEL).mask },
    { call: "a later token changes the first output", expected: { kind: "value", value: true }, why: "No causal isolation in an encoder.", run: () => !close(encoderForward(ids(["the", "cat", "sat"]), [true, true, true], MODEL).output.slice(0, 1), encoderForward(ids(["the", "cat", "ran"]), [true, true, true], MODEL).output.slice(0, 1)) },
    { call: "Post-LN: output = last block, no final norm", expected: { kind: "value", value: true }, why: "Each Post-LN block already ends in a norm.", run: () => { const r = encoderForward(SRC, REAL, buildModel("post")); return close(r.output, r.layers[1] ?? []); } },
    { call: "encoderForward([], [], MODEL)", expected: { kind: "throws", problem: "too-long" }, why: "No tokens.", run: () => encoderForward([], [], MODEL) },
    { call: "encoderForward(SRC, 3 flags, MODEL)", expected: { kind: "throws", problem: "invalid-mask" }, why: "7 tokens need 7 flags.", run: () => encoderForward(SRC, [true, true, true], MODEL) },
  ],
  "decoder-only": [
    { call: "decoderOnlyForward(<bos> a cat sat).logits shape", expected: { kind: "value", value: [4, 12] }, why: "A next-token score for every vocabulary entry at every position.", run: () => dims(DEC_ONLY.logits) },
    { call: "a decoder-only block has no cross-attention", expected: { kind: "value", value: false }, why: "There is no encoder to attend to.", run: () => "crossAttention" in DECODER_ONLY_BLOCK },
    { call: "logits = vocabularyProjection(output)", expected: { kind: "value", value: true }, why: "Final norm, then the tied head.", run: () => close(DEC_ONLY.logits, vocabularyProjection(DEC_ONLY.output, MODEL)) },
    { call: "position 0 sees only <bos>", expected: { kind: "value", value: true }, why: "The logits at 0 equal those of the one-token sequence <bos>.", run: () => close(decoderOnlyForward([BOS], MODEL).logits, DEC_ONLY.logits.slice(0, 1)) },
    { call: "the mask used", expected: { kind: "value", value: decoderMask(ALL4) }, why: "Causal over 4 positions.", run: () => DEC_ONLY.mask },
    { call: "one token works", expected: { kind: "value", value: [1, 12] }, why: "The first step of generation.", run: () => dims(decoderOnlyForward([BOS], MODEL).logits) },
    { call: "every attention row sums to 1", expected: { kind: "value", value: true }, why: "Masked softmax renormalises over the allowed keys.", run: () => DEC_ONLY.blocks.every((b) => b.attention.heads.every((h) => h.weights.every((r) => Math.abs(r.reduce((a, c) => a + c, 0) - 1) < 1e-12))) },
    { call: "decoderOnlyForward([], MODEL)", expected: { kind: "throws", problem: "too-long" }, why: "No tokens.", run: () => decoderOnlyForward([], MODEL) },
    { call: "decoderOnlyForward([-1], MODEL)", expected: { kind: "throws", problem: "shape-mismatch" }, why: "Ids are whole numbers from 0.", run: () => decoderOnlyForward([-1], MODEL) },
  ],
  "decoder-layer": [
    { call: "decoderLayer(D, E, P, \"pre\", masks).output shape", expected: { kind: "value", value: [4, 8] }, why: "[n_target × d_model].", run: () => dims(LAYER.output) },
    { call: "number of norms", expected: { kind: "value", value: 3 }, why: "One per sub-layer: self, cross, FFN.", run: () => LAYER.norms.length },
    { call: "afterSelf = D + SelfAttn(N₁(D))", expected: { kind: "value", value: true }, why: "The first residual.", run: () => close(LAYER.afterSelf, D.map((r, i) => r.map((v, j) => v + (LAYER.self.output[i]?.[j] ?? 0)))) },
    { call: "afterCross = afterSelf + CrossAttn(N₂(afterSelf), E)", expected: { kind: "value", value: true }, why: "The second residual.", run: () => close(LAYER.afterCross, LAYER.afterSelf.map((r, i) => r.map((v, j) => v + (LAYER.cross.output[i]?.[j] ?? 0)))) },
    { call: "output = afterCross + FFN(N₃(afterCross))", expected: { kind: "value", value: true }, why: "The third residual.", run: () => close(LAYER.output, LAYER.afterCross.map((r, i) => r.map((v, j) => v + (LAYER.ffn.output[i]?.[j] ?? 0)))) },
    { call: "cross-attention weights shape", expected: { kind: "value", value: [4, 7] }, why: "Target × source.", run: () => dims(LAYER.cross.heads[0]?.weights ?? []) },
    { call: "self-attention is causal over the target", expected: { kind: "value", value: true }, why: "Rows 0–2 ignore a change at position 3.", run: () => close(decoderLayer(embedTokens(ids(["<bos>", "a", "cat", "ran"]), EMBEDDINGS), MEMORY, DECODER_LAYER, "pre", { self: decoderMask(ALL4), cross: crossMask(4, REAL) }).output.slice(0, 3), LAYER.output.slice(0, 3)) },
    { call: "decoderLayer(D, E with 4 columns, …)", expected: { kind: "throws", problem: "shape-mismatch" }, why: "The memory must have d_model = 8 columns.", run: () => decoderLayer(D, MEMORY.map((r) => r.slice(0, 4)), DECODER_LAYER, "pre", { self: decoderMask(ALL4), cross: crossMask(4, REAL) }) },
    { call: "decoderLayer([], E, …)", expected: { kind: "throws", problem: "empty-matrix" }, why: "No target tokens.", run: () => decoderLayer([], MEMORY, DECODER_LAYER, "pre", { self: decoderMask(ALL4), cross: crossMask(4, REAL) }) },
  ],
  "encoder-decoder": [
    { call: "encoderDecoderForward(SRC, REAL, TGT).logits shape", expected: { kind: "value", value: [4, 12] }, why: "One distribution per TARGET position.", run: () => dims(ENC_DEC.logits) },
    { call: "the encoder output (memory) shape", expected: { kind: "value", value: [7, 8] }, why: "Computed once from the source.", run: () => dims(ENC_DEC.encoder.output) },
    { call: "cross keys come from the encoder output", expected: { kind: "value", value: true }, why: "K = memory · W_K in every decoder layer.", run: () => close(ENC_DEC.layers[0]?.cross.key ?? [], linearProjection(ENC_DEC.encoder.output, CROSS_W.wk)) },
    { call: "causal over the target", expected: { kind: "value", value: true }, why: "Changing target token 3 leaves positions 0–2.", run: () => close(encoderDecoderForward(SRC, REAL, ids(["<bos>", "a", "cat", "ran"]), MODEL).logits.slice(0, 3), ENC_DEC.logits.slice(0, 3)) },
    { call: "the whole source is visible from position 0", expected: { kind: "value", value: true }, why: "Changing a source token changes even the first target logits.", run: () => !close(encoderDecoderForward(ids(["the", "dog", "sat", "on", "the", "mat", "<pad>"]), REAL, TGT, MODEL).logits.slice(0, 1), ENC_DEC.logits.slice(0, 1)) },
    { call: "the padded source token is ignored", expected: { kind: "value", value: true }, why: "Writing “dog” under <pad> changes nothing.", run: () => close(encoderDecoderForward(ids(["the", "cat", "sat", "on", "the", "mat", "dog"]), REAL, TGT, MODEL).logits, ENC_DEC.logits) },
    { call: "source of 3, target of 6", expected: { kind: "value", value: [6, 12] }, why: "Lengths are independent; cross weights are [6 × 3].", run: () => dims(encoderDecoderForward(ids(["the", "cat", "sat"]), [true, true, true], ids(["<bos>", "a", "cat", "sat", "on", "the"]), MODEL).logits) },
    { call: "encoderDecoderForward(SRC, [true], TGT)", expected: { kind: "throws", problem: "invalid-mask" }, why: "One flag per source token.", run: () => encoderDecoderForward(SRC, [true], TGT, MODEL) },
    { call: "encoderDecoderForward(SRC, REAL, [])", expected: { kind: "throws", problem: "too-long" }, why: "The target needs at least <bos>.", run: () => encoderDecoderForward(SRC, REAL, [], MODEL) },
  ],
  "vocabulary-head": [
    { call: "vocabularyProjection([[1, 0, 0, 0, 0, 0, 0, 0]], MODEL)", expected: { kind: "value", value: [EMBEDDINGS.table.map((r) => r[0] ?? 0)] }, why: "Tied head: h · Eᵀ picks column 0 of the table.", run: () => vocabularyProjection([[1, 0, 0, 0, 0, 0, 0, 0]], MODEL) },
    { call: "decoder logits shape", expected: { kind: "value", value: [4, 12] }, why: "[n × V].", run: () => dims(vocabularyProjection(DEC_ONLY.output, MODEL)) },
    { call: "an untied head W [8 × 12] with W[0][5] = 1", expected: { kind: "value", value: [[0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0]] }, why: "h · W: 2 · 1 lands on logit 5.", run: () => vocabularyProjection([[2, 0, 0, 0, 0, 0, 0, 0]], { embeddings: EMBEDDINGS, outputWeights: Array.from({ length: 8 }, (_, i) => Array.from({ length: 12 }, (_, j) => (i === 0 && j === 5 ? 1 : 0))) }) },
    { call: "a bias of ones", expected: { kind: "value", value: [EMBEDDINGS.table.map((r) => (r[0] ?? 0) + 1)] }, why: "Added to every logit.", run: () => vocabularyProjection([[1, 0, 0, 0, 0, 0, 0, 0]], MODEL, Array.from({ length: 12 }, () => 1)) },
    { call: "argmax of logits = argmax of softmax", expected: { kind: "value", value: true }, why: "Softmax is monotonic, so greedy prediction can skip it.", run: () => DEC_ONLY.logits.every((r) => argmax(r) === argmax(softmax(r))) },
    { call: "softmax of the last logits sums to 1", expected: { kind: "value", value: true }, why: "A probability distribution over 12 tokens.", run: () => Math.abs(softmax(DEC_ONLY.logits[3] ?? []).reduce((a, b) => a + b, 0) - 1) < 1e-12 },
    { call: "MLM: encoder output through the head", expected: { kind: "value", value: [7, 12] }, why: "A BERT-style model predicts a token at every (masked) position.", run: () => dims(vocabularyProjection(MEMORY, MODEL)) },
    { call: "vocabularyProjection([[1, 2, 3, 4]], MODEL)", expected: { kind: "throws", problem: "shape-mismatch" }, why: "Hidden states must have d_model = 8 values.", run: () => vocabularyProjection([[1, 2, 3, 4]], MODEL) },
    { call: "vocabularyProjection(h, MODEL, bias of 3)", expected: { kind: "throws", problem: "shape-mismatch" }, why: "One bias per vocabulary entry (12).", run: () => vocabularyProjection([[1, 0, 0, 0, 0, 0, 0, 0]], MODEL, [1, 1, 1]) },
  ],
  testing: [
    { call: "GPT-2 small (+ 1,024 × 768 learned positions)", expected: { kind: "value", value: 124_439_808 }, why: "The published count: tied embeddings, 12 blocks of 7,087,872, a final LayerNorm.", run: () => architectureParameterCount("decoder-only", GPT2).total + 1024 * 768 },
    { call: "its 12 decoder blocks and final norm", expected: { kind: "value", value: 12 * 7_087_872 + 1536 }, why: "blockParameterCount × 12 + γ, β.", run: () => architectureParameterCount("decoder-only", GPT2).decoder },
    { call: "cross-attention added by encoder-decoder (6 layers)", expected: { kind: "value", value: 6 * (4 * 768 * 768 + 4 * 768 + 2 * 768) }, why: "Per layer: W_Q, W_K, W_V, W_O with biases, plus a third LayerNorm.", run: () => architectureParameterCount("encoder-decoder", { ...GPT2, encoderLayers: 6, decoderLayers: 6 }).decoder - architectureParameterCount("decoder-only", { ...GPT2, decoderLayers: 6 }).decoder },
    { call: "encoder-only has no decoder parameters", expected: { kind: "value", value: 0 }, why: "BERT is a stack of encoder blocks.", run: () => architectureParameterCount("encoder-only", { ...GPT2, encoderLayers: 12 }).decoder },
    { call: "an untied head adds V · d_model", expected: { kind: "value", value: 50257 * 768 }, why: "A separate [768 × 50,257] output matrix.", run: () => architectureParameterCount("decoder-only", { ...GPT2, tiedEmbeddings: false }).head },
    { call: "the lesson model, encoder-decoder", expected: { kind: "value", value: 3136 }, why: "96 embeddings + 2·600 + 16 encoder + 2·(600 + 304) + 16 decoder.", run: () => architectureParameterCount("encoder-decoder", TINY).total },
    { call: "architectureParameterCount(…, vocabSize 0)", expected: { kind: "throws", problem: "invalid-dimension" }, why: "A vocabulary needs at least one token.", run: () => architectureParameterCount("decoder-only", { ...TINY, vocabSize: 0 }) },
    { call: "architectureParameterCount(…, 3 heads, d_model 8)", expected: { kind: "throws", problem: "invalid-heads" }, why: "8 does not divide into 3 heads.", run: () => architectureParameterCount("decoder-only", { ...TINY, heads: 3 }) },
  ],
};

// ── Runners ─────────────────────────────────────────────────────────────────

function attempt(calculate: () => { label: string; value: string }[]): RunnerOutput {
  try {
    return { ok: true, rows: calculate() };
  } catch (error) {
    if (!(error instanceof AttentionError)) throw error;
    return { ok: true, rows: [{ label: "refused", value: `✗ ${error.problem}: ${error.message}` }] };
  }
}

const VOCAB: readonly string[] = VOCABULARY;
export const MAX_RUNNER_TOKENS = 8;

/** “the cat <pad>” → ids, refusing words outside the closed 12-token vocabulary. */
export function parseTokens(text: string, name = "The tokens"): Parsed<number[]> {
  const pieces = text.trim().split(/\s+/).filter((piece) => piece !== "");
  if (pieces.length === 0) return { ok: false, message: `${name} need at least one word.` };
  if (pieces.length > MAX_RUNNER_TOKENS) return { ok: false, message: `${name}: use at most ${MAX_RUNNER_TOKENS} words here.` };
  const result: number[] = [];
  for (const piece of pieces) {
    const id = VOCAB.indexOf(piece);
    if (id < 0) return { ok: false, message: `${name}: “${piece}” is not in the vocabulary (${VOCAB.join(" ")}).` };
    result.push(id);
  }
  return { ok: true, value: result };
}
const realOf = (tokens: readonly number[]) => tokens.map((t) => t !== PAD);
const wordsOf = (tokens: readonly number[]) => tokens.map((t) => VOCAB[t] ?? "?").join(" ");
const top = (logits: readonly number[], k = 3) => {
  const p = softmax(logits);
  return [...p.keys()]
    .sort((a, b) => (p[b] ?? 0) - (p[a] ?? 0))
    .slice(0, k)
    .map((i) => `${VOCAB[i] ?? "?"} ${num(p[i] ?? 0)}`)
    .join(", ");
};
const SOURCE_TEXT = EXAMPLE_SOURCE.join(" ");
const TARGET_TEXT = EXAMPLE_TARGET.join(" ");

export const TA_RUNNERS: Readonly<Record<TaCourseLessonId, RunnerSpec>> = {
  configuration: {
    intro: `Type up to ${MAX_RUNNER_TOKENS} words from the vocabulary (${VOCAB.join(" ")}). The runner looks each up and adds its position vector.`,
    inputs: [{ label: "Tokens", defaultValue: "the cat sat" }],
    samples: [
      { label: "Lesson", values: ["the cat sat"] },
      { label: "Repeated word", values: ["the the the"] },
      { label: "Unknown word", values: ["the bird"] },
    ],
    run: ([text = ""]) => {
      const tokens = parseTokens(text);
      if (!tokens.ok) return tokens;
      return attempt(() => {
        const x = embedTokens(tokens.value, EMBEDDINGS);
        const summary = describeModel(MODEL);
        return [
          { label: "token ids", value: row(tokens.value) },
          { label: "E[first id]", value: row(EMBEDDINGS.table[tokens.value[0] ?? 0] ?? []) },
          { label: "position 0", value: row(createPositionalEncodingMatrix(1, 8)[0] ?? []) },
          { label: "x (embeddings + positions)", value: matrix(x) },
          { label: "shape", value: shape(x) },
          { label: "model", value: `d_model ${summary.dModel}, V ${summary.vocabSize}, ${summary.heads} heads, layers ${summary.encoderLayers}/${summary.decoderOnlyLayers}/${summary.decoderLayers}, tied ${summary.tied ? "yes" : "no"}` },
        ];
      });
    },
  },
  "encoder-masks": {
    intro: "Type a source sentence; <pad> marks padding. The runner builds the encoder mask and runs the first encoder block.",
    inputs: [{ label: "Source", defaultValue: SOURCE_TEXT }],
    samples: [
      { label: "Lesson", values: [SOURCE_TEXT] },
      { label: "Two pads", values: ["the dog ran <pad> <pad>"] },
      { label: "All padding", values: ["<pad> <pad>"] },
    ],
    run: ([text = ""]) => {
      const tokens = parseTokens(text, "The source");
      if (!tokens.ok) return tokens;
      return attempt(() => {
        const run = encoderForward(tokens.value, realOf(tokens.value), MODEL);
        const head = run.blocks[0]?.attention;
        return [
          { label: "mask", value: flags(run.mask) },
          { label: "block 1 head 1 weights", value: matrix(head?.heads[0]?.weights ?? []) },
          { label: "fully masked rows", value: (head?.fullyMaskedRows ?? []).map((f, i) => (f ? i : -1)).filter((i) => i >= 0).join(", ") || "none" },
        ];
      });
    },
  },
  "causal-masks": {
    intro: "Type a target sequence. The runner builds the causal mask and shows the first decoder-only block's attention.",
    inputs: [{ label: "Target", defaultValue: TARGET_TEXT }],
    samples: [
      { label: "Lesson", values: [TARGET_TEXT] },
      { label: "One token", values: ["<bos>"] },
      { label: "Eight tokens", values: ["<bos> the cat sat on the mat ."] },
    ],
    run: ([text = ""]) => {
      const tokens = parseTokens(text, "The target");
      if (!tokens.ok) return tokens;
      return attempt(() => {
        const run = decoderOnlyForward(tokens.value, MODEL);
        return [
          { label: "mask", value: flags(run.mask) },
          { label: "allowed pairs", value: `${run.mask.flat().filter(Boolean).length} of ${tokens.value.length ** 2}` },
          { label: "block 1 head 1 weights", value: matrix(run.blocks[0]?.attention.heads[0]?.weights ?? []) },
        ];
      });
    },
  },
  "cross-attention": {
    intro: "Type a source (with optional <pad>) and a target. Queries come from the embedded target, keys and values from the encoder output.",
    inputs: [
      { label: "Source", defaultValue: SOURCE_TEXT },
      { label: "Target", defaultValue: TARGET_TEXT },
    ],
    samples: [
      { label: "Lesson", values: [SOURCE_TEXT, TARGET_TEXT] },
      { label: "Short source", values: ["the dog", TARGET_TEXT] },
      { label: "Long target", values: ["cat sat", "<bos> a cat sat on the mat ."] },
    ],
    run: ([s = "", t = ""]) => {
      const source = parseTokens(s, "The source");
      if (!source.ok) return source;
      const target = parseTokens(t, "The target");
      if (!target.ok) return target;
      return attempt(() => {
        const memory = encoderForward(source.value, realOf(source.value), MODEL).output;
        const mask = crossMask(target.value.length, realOf(source.value));
        const r = crossAttention(embedTokens(target.value, EMBEDDINGS), memory, CROSS_W, CONFIG, mask);
        return [
          { label: "Q / K / V shapes", value: `${shape(r.query)} / ${shape(r.key)} / ${shape(r.value)}` },
          { label: "cross mask", value: flags(mask) },
          { label: "head 1 weights", value: matrix(r.heads[0]?.weights ?? []) },
          { label: "output shape", value: shape(r.output) },
        ];
      });
    },
  },
  "encoder-stack": {
    intro: "Type a source. The runner runs both encoder blocks and the final norm, printing the first token's vector after each stage.",
    inputs: [{ label: "Source", defaultValue: SOURCE_TEXT }],
    samples: [
      { label: "Lesson", values: [SOURCE_TEXT] },
      { label: "Changed last word", values: ["the cat sat on the dog <pad>"] },
      { label: "Unknown word", values: ["the bird"] },
    ],
    run: ([text = ""]) => {
      const tokens = parseTokens(text, "The source");
      if (!tokens.ok) return tokens;
      return attempt(() => {
        const run = encoderForward(tokens.value, realOf(tokens.value), MODEL);
        return [
          { label: "input, token 0", value: row(run.input[0] ?? []) },
          ...run.layers.map((l, i) => ({ label: `block ${i + 1}, token 0`, value: row(l[0] ?? []) })),
          { label: "final norm, token 0", value: row(run.output[0] ?? []) },
          { label: "output shape", value: shape(run.output) },
        ];
      });
    },
  },
  "decoder-only": {
    intro: "Type a prefix starting with <bos>. The runner runs the GPT-style stack and shows the three most likely next tokens at every position (synthetic weights: meaningless guesses).",
    inputs: [{ label: "Tokens", defaultValue: TARGET_TEXT }],
    samples: [
      { label: "Lesson", values: [TARGET_TEXT] },
      { label: "Changed last word", values: ["<bos> a cat ran"] },
      { label: "Too long (9 words)", values: ["<bos> a cat sat on the mat . <eos>"] },
    ],
    run: ([text = ""]) => {
      const tokens = parseTokens(text);
      if (!tokens.ok) return tokens;
      return attempt(() => {
        const run = decoderOnlyForward(tokens.value, MODEL);
        return [{ label: "logits shape", value: shape(run.logits) }, ...run.logits.map((l, i) => ({ label: `after “${VOCAB[tokens.value[i] ?? 0]}”`, value: top(l) }))];
      });
    },
  },
  "decoder-layer": {
    intro: "Type a source and a target. The runner runs the first encoder-decoder decoder layer and prints the last target token after each sub-layer.",
    inputs: [
      { label: "Source", defaultValue: SOURCE_TEXT },
      { label: "Target", defaultValue: TARGET_TEXT },
    ],
    samples: [
      { label: "Lesson", values: [SOURCE_TEXT, TARGET_TEXT] },
      { label: "Other source", values: ["the dog ran", TARGET_TEXT] },
      { label: "Bad word", values: [SOURCE_TEXT, "<bos> bird"] },
    ],
    run: ([s = "", t = ""]) => {
      const source = parseTokens(s, "The source");
      if (!source.ok) return source;
      const target = parseTokens(t, "The target");
      if (!target.ok) return target;
      return attempt(() => {
        const real = realOf(source.value);
        const memory = encoderForward(source.value, real, MODEL).output;
        const n = target.value.length;
        const r = decoderLayer(embedTokens(target.value, EMBEDDINGS), memory, DECODER_LAYER, "pre", { self: decoderMask(target.value.map(() => true)), cross: crossMask(n, real) });
        return [
          { label: "after self-attention", value: row(r.afterSelf[n - 1] ?? []) },
          { label: "after cross-attention", value: row(r.afterCross[n - 1] ?? []) },
          { label: "after FFN (output)", value: row(r.output[n - 1] ?? []) },
          { label: "cross weights (head 1), last row", value: row(r.cross.heads[0]?.weights[n - 1] ?? []) },
        ];
      });
    },
  },
  "encoder-decoder": {
    intro: "Type a source and a target (the target starts with <bos>; during training it is the reference shifted right). The runner runs the full model.",
    inputs: [
      { label: "Source", defaultValue: SOURCE_TEXT },
      { label: "Target", defaultValue: TARGET_TEXT },
    ],
    samples: [
      { label: "Lesson", values: [SOURCE_TEXT, TARGET_TEXT] },
      { label: "Different lengths", values: ["cat", "<bos> a cat sat on the mat"] },
      { label: "Padded source", values: ["the dog <pad> <pad>", "<bos> a dog"] },
    ],
    run: ([s = "", t = ""]) => {
      const source = parseTokens(s, "The source");
      if (!source.ok) return source;
      const target = parseTokens(t, "The target");
      if (!target.ok) return target;
      return attempt(() => {
        const r = encoderDecoderForward(source.value, realOf(source.value), target.value, MODEL);
        return [
          { label: "memory / logits", value: `${shape(r.encoder.output)} / ${shape(r.logits)}` },
          { label: "cross weights per layer", value: shape(r.layers[0]?.cross.heads[0]?.weights ?? []) },
          ...r.logits.map((l, i) => ({ label: `after “${VOCAB[target.value[i] ?? 0]}”`, value: top(l) })),
        ];
      });
    },
  },
  "vocabulary-head": {
    intro: "Type a prefix. The runner projects the last hidden state onto the 12 vocabulary embeddings (tied head) and picks the largest logit.",
    inputs: [{ label: "Tokens", defaultValue: TARGET_TEXT }],
    samples: [
      { label: "Lesson", values: [TARGET_TEXT] },
      { label: "One token", values: ["<bos>"] },
      { label: "Empty", values: [""] },
    ],
    run: ([text = ""]) => {
      const tokens = parseTokens(text);
      if (!tokens.ok) return tokens;
      return attempt(() => {
        const run = decoderOnlyForward(tokens.value, MODEL);
        const last = run.logits[run.logits.length - 1] ?? [];
        return [
          { label: "last hidden state", value: row(run.output[run.output.length - 1] ?? []) },
          { label: "logits (12)", value: row(last) },
          { label: "softmax, top 3", value: top(last) },
          { label: "greedy prediction", value: `${VOCAB[argmax(last)] ?? "?"} (id ${argmax(last)})` },
          { label: "prefix", value: wordsOf(tokens.value) },
        ];
      });
    },
  },
  testing: {
    intro: "Type a model's sizes; the runner counts parameters for each family with the same sizes.",
    inputs: [
      { label: "d_model", defaultValue: "768" },
      { label: "heads", defaultValue: "12" },
      { label: "d_ff", defaultValue: "3072" },
      { label: "vocabulary V", defaultValue: "50257" },
      { label: "layers (encoder decoder)", defaultValue: "12 12" },
      { label: "tied head (yes/no)", defaultValue: "yes" },
    ],
    samples: [
      { label: "GPT-2 small sizes", values: ["768", "12", "3072", "50257", "12 12", "yes"] },
      { label: "Lesson model", values: ["8", "2", "16", "12", "2 2", "yes"] },
      { label: "Bad heads", values: ["10", "3", "40", "100", "1 1", "no"] },
    ],
    run: ([d = "", h = "", f = "", v = "", layers = "", tied = ""]) => {
      const dModel = parseWhole(d, 1, 65_536);
      const heads = parseWhole(h, 1, 1024);
      const dFf = parseWhole(f, 1, 1_000_000);
      const vocabSize = parseWhole(v, 0, 10_000_000);
      const [encText = "", decText = ""] = layers.trim().split(/\s+/);
      const enc = parseWhole(encText, 0, 200);
      const dec = parseWhole(decText, 0, 200);
      const tiedAnswer = tied.trim().toLowerCase();
      if (dModel === null || heads === null || dFf === null || vocabSize === null) return { ok: false, message: "d_model, heads, d_ff and V must be whole numbers." };
      if (enc === null || dec === null) return { ok: false, message: "Give two layer counts, e.g. “12 12”." };
      if (tiedAnswer !== "yes" && tiedAnswer !== "no") return { ok: false, message: "Tied head: answer yes or no." };
      const config: ArchitectureConfig = { dModel, heads, dFf, ffn: "standard", norm: "layer", vocabSize, encoderLayers: enc, decoderLayers: dec, tiedEmbeddings: tiedAnswer === "yes" };
      const kinds: ArchitectureKind[] = ["encoder-only", "decoder-only", "encoder-decoder"];
      return attempt(() =>
        kinds.map((kind) => {
          const c = architectureParameterCount(kind, config);
          return { label: kind, value: `${c.total.toLocaleString("en-US")} (embeddings ${c.embeddings.toLocaleString("en-US")}, encoder ${c.encoder.toLocaleString("en-US")}, decoder ${c.decoder.toLocaleString("en-US")}, head ${c.head.toLocaleString("en-US")})` };
        }),
      );
    },
  },
};

// ── Exercises ───────────────────────────────────────────────────────────────

const m = (a: readonly unknown[], i: number) => a[i] as Rows;
const ns = (a: readonly unknown[], i: number) => a[i] as number[];
const bs = (a: readonly unknown[], i: number) => a[i] as boolean[];
const n = (a: readonly unknown[], i: number) => a[i] as number;
const TABLE = EMBEDDINGS.table;
const X_SRC = embedTokens(SRC, EMBEDDINGS);
const X_TGT = D;
const H = DECODER_LAYER.crossAttention.weights;
/** softmax(Q·Kᵀ/√d)·V with Q from the first argument and K, V from the second, one full-width head. */
const refCross = (decoder: Rows, encoder: Rows) => scaledDotProductAttention(linearProjection(decoder, H.wq), linearProjection(encoder, H.wk), linearProjection(encoder, H.wv)).output;
const SHORT_SRC = ids(["the", "dog", "ran", "<pad>"]);
const SHORT_REAL = realOf(SHORT_SRC);
const layerParams = (d: number, dFf: number, heads: number) => architectureParameterCount("encoder-decoder", { dModel: d, heads, dFf, ffn: "standard", norm: "layer", vocabSize: 1, encoderLayers: 0, decoderLayers: 1, tiedEmbeddings: true }).decoder - 2 * d;

export const TA_EXERCISES: Readonly<Record<TaCourseLessonId, CandidateExercise>> = {
  configuration: {
    prompt: "Three versions of embed(ids, table): look up each id's row and add the sinusoidal vector of its POSITION.",
    cases: [
      { call: "embed(<bos> a cat sat, E)", args: [TGT, TABLE], expected: { kind: "value", value: embedTokens(TGT, EMBEDDINGS) }, why: "The library's embedTokens." },
      { call: "embed([3, 3], E)", args: [[3, 3], TABLE], expected: { kind: "value", value: embedTokens([3, 3], EMBEDDINGS) }, why: "The same word at positions 0 and 1 gets different vectors." },
      { call: "embed([0], E)", args: [[0], TABLE], expected: { kind: "value", value: [(TABLE[0] ?? []).map((v, j) => v + (pe0[j] ?? 0))] }, why: "Position 0's vector is [0, 1, 0, 1, …]." },
    ],
    candidates: [
      { id: "v1", snippet: "embed-v1", run: (a) => embedV1(ns(a, 0), m(a, 1)), bug: null },
      { id: "v2", snippet: "embed-v2", run: (a) => embedV2(ns(a, 0), m(a, 1)), bug: "Indexes the position table by the token ID instead of its position: a word always gets the same “position”, so order is lost again." },
      { id: "v3", snippet: "embed-v3", run: (a) => embedV3(ns(a, 0), m(a, 1)), bug: "Adds no positions at all: attention is permutation-equivariant, so the model cannot tell “cat sat” from “sat cat”." },
    ],
  },
  "encoder-masks": {
    prompt: "Three versions of encoderMask(real): allowed[i][j] is true when key j is a real token.",
    cases: [
      { call: "encoderMask([true, true, false])", args: [[true, true, false]], expected: { kind: "value", value: [[true, true, false], [true, true, false], [true, true, false]] }, why: "Block the padded key column." },
      { call: "encoderMask([false, true])", args: [[false, true]], expected: { kind: "value", value: [[false, true], [false, true]] }, why: "Padding is a property of keys, not of query rows." },
      { call: "encoderMask([true, true])", args: [[true, true]], expected: { kind: "value", value: [[true, true], [true, true]] }, why: "Bidirectional: token 0 sees token 1." },
    ],
    candidates: [
      { id: "v1", snippet: "encoder-mask-v1", run: (a) => encoderMaskV1(bs(a, 0)), bug: "Masks query ROWS instead of key columns: real tokens still attend to the padding, and a padded row is blocked entirely." },
      { id: "v2", snippet: "encoder-mask-v2", run: (a) => encoderMaskV2(bs(a, 0)), bug: null },
      { id: "v3", snippet: "encoder-mask-v3", run: (a) => encoderMaskV3(bs(a, 0)), bug: "Adds a causal condition (j ≤ i): an encoder is bidirectional, so token 0 must see later tokens." },
    ],
  },
  "causal-masks": {
    prompt: "Three versions of decoderMask(real): token i sees real keys j ≤ i.",
    cases: [
      { call: "decoderMask([true, true, true])", args: [[true, true, true]], expected: { kind: "value", value: [[true, false, false], [true, true, false], [true, true, true]] }, why: "Lower triangle including the diagonal." },
      { call: "decoderMask([true])", args: [[true]], expected: { kind: "value", value: [[true]] }, why: "A token always sees itself." },
      { call: "decoderMask([true, false])", args: [[true, false]], expected: { kind: "value", value: [[true, false], [true, false]] }, why: "Causal AND not padding." },
    ],
    candidates: [
      { id: "v1", snippet: "decoder-mask-v1", run: (a) => decoderMaskV1(bs(a, 0)), bug: "Uses j < i, excluding the diagonal: token 0 has no allowed key at all, and no token sees itself." },
      { id: "v2", snippet: "decoder-mask-v2", run: (a) => decoderMaskV2(bs(a, 0)), bug: "Uses j ≥ i: every token sees the FUTURE and not the past — the opposite of causal." },
      { id: "v3", snippet: "decoder-mask-v3", run: (a) => decoderMaskV3(bs(a, 0)), bug: null },
    ],
  },
  "cross-attention": {
    prompt: "Three versions of one cross-attention head: Q from the decoder states, K and V from the encoder states.",
    cases: [
      { call: "crossHead(D[4 × 8], E[7 × 8], W_Q, W_K, W_V)", args: [X_TGT, MEMORY, H.wq, H.wk, H.wv], expected: { kind: "value", value: refCross(X_TGT, MEMORY) }, why: "One output row per TARGET token: [4 × 8]." },
      { call: "crossHead(D, E[1 × 8], …)", args: [X_TGT, MEMORY.slice(0, 1), H.wq, H.wk, H.wv], expected: { kind: "value", value: X_TGT.map(() => linearProjection(MEMORY.slice(0, 1), H.wv)[0] ?? []) }, why: "One source token: every query copies its value vector." },
      { call: "crossHead(E as decoder, D as encoder, …) shape", args: [MEMORY, X_TGT, H.wq, H.wk, H.wv], expected: { kind: "value", value: refCross(MEMORY, X_TGT) }, why: "Roles swap with the arguments: 7 query rows now." },
    ],
    candidates: [
      { id: "v1", snippet: "cross-head-v1", run: (a) => crossHeadV1(m(a, 0), m(a, 1), m(a, 2), m(a, 3), m(a, 4)), bug: null },
      { id: "v2", snippet: "cross-head-v2", run: (a) => crossHeadV2(m(a, 0), m(a, 1), m(a, 2), m(a, 3), m(a, 4)), bug: "Takes K and V from the decoder: that is self-attention, and the source is never read." },
      { id: "v3", snippet: "cross-head-v3", run: (a) => crossHeadV3(m(a, 0), m(a, 1), m(a, 2), m(a, 3), m(a, 4)), bug: "Swaps the roles: queries from the encoder and keys/values from the decoder, so the output has one row per SOURCE token." },
    ],
  },
  "encoder-stack": {
    prompt: "Three versions of encoderStack(x, real): run every encoder block on the previous block's output with the padding mask, then the final norm.",
    cases: [
      { call: "encoderStack(embed(SRC), REAL)", args: [X_SRC, REAL], expected: { kind: "value", value: encoderForward(SRC, REAL, MODEL).output }, why: "The library's encoderForward." },
      { call: "encoderStack(embed(the dog ran <pad>), …)", args: [embedTokens(SHORT_SRC, EMBEDDINGS), SHORT_REAL], expected: { kind: "value", value: encoderForward(SHORT_SRC, SHORT_REAL, MODEL).output }, why: "Another padded source." },
    ],
    candidates: [
      { id: "v1", snippet: "encoder-stack-v1", run: (a) => encoderStackV1(m(a, 0), bs(a, 1)), bug: "Feeds the original x to every block instead of the stream: only the last block's work survives." },
      { id: "v2", snippet: "encoder-stack-v2", run: (a) => encoderStackV2(m(a, 0), bs(a, 1)), bug: null },
      { id: "v3", snippet: "encoder-stack-v3", run: (a) => encoderStackV3(m(a, 0), bs(a, 1)), bug: "Uses the decoder's causal mask: encoder tokens can no longer see later words." },
    ],
  },
  "decoder-only": {
    prompt: "Three versions of decoderOnly(x): causal blocks, then the final norm (Pre-LN).",
    cases: [
      { call: "decoderOnly(embed(<bos> a cat sat))", args: [X_TGT], expected: { kind: "value", value: DEC_ONLY.output }, why: "The library's decoderOnlyForward (before the head)." },
      { call: "decoderOnly(embed(<bos>))", args: [embedTokens([BOS], EMBEDDINGS)], expected: { kind: "value", value: decoderOnlyForward([BOS], MODEL).output }, why: "One token: the mask makes no difference, the final norm still does." },
    ],
    candidates: [
      { id: "v1", snippet: "decoder-only-v1", run: (a) => decoderOnlyV1(m(a, 0)), bug: "Passes no mask: attention is bidirectional, so each position sees the token it should predict." },
      { id: "v2", snippet: "decoder-only-v2", run: (a) => decoderOnlyV2(m(a, 0)), bug: "Forgets the final norm: Pre-LN blocks never normalise the residual stream, so the head reads un-normalised states." },
      { id: "v3", snippet: "decoder-only-v3", run: (a) => decoderOnlyV3(m(a, 0)), bug: null },
    ],
  },
  "decoder-layer": {
    prompt: "Three versions of a Pre-LN decoder layer: causal self-attention, cross-attention to the memory, FFN — each with a norm and a residual.",
    cases: [
      { call: "decoderLayer(D, memory, REAL)", args: [X_TGT, MEMORY, REAL], expected: { kind: "value", value: LAYER.output }, why: "The library's decoderLayer." },
      { call: "decoderLayer(D[:1], memory, REAL)", args: [X_TGT.slice(0, 1), MEMORY, REAL], expected: { kind: "value", value: decoderLayer(X_TGT.slice(0, 1), MEMORY, DECODER_LAYER, "pre", { self: [[true]], cross: crossMask(1, REAL) }).output }, why: "One target token." },
    ],
    candidates: [
      { id: "v1", snippet: "decoder-layer-v1", run: (a) => decoderLayerV1(m(a, 0), m(a, 1), bs(a, 2)), bug: null },
      { id: "v2", snippet: "decoder-layer-v2", run: (a) => decoderLayerV2(m(a, 0), m(a, 1), bs(a, 2)), bug: "Drops the residual around cross-attention: the self-attention result is thrown away." },
      { id: "v3", snippet: "decoder-layer-v3", run: (a) => decoderLayerV3(m(a, 0), m(a, 1), bs(a, 2)), bug: "Runs cross-attention before self-attention: the queries no longer carry the target's context." },
    ],
  },
  "encoder-decoder": {
    prompt: "Three versions of the full encoder-decoder forward pass, returning [n_target × V] logits.",
    cases: [
      { call: "encoderDecoder(SRC, REAL, TGT)", args: [SRC, REAL, TGT], expected: { kind: "value", value: ENC_DEC.logits }, why: "The library's encoderDecoderForward." },
      { call: "encoderDecoder(the dog ran <pad>, …, <bos> a dog)", args: [SHORT_SRC, SHORT_REAL, ids(["<bos>", "a", "dog"])], expected: { kind: "value", value: encoderDecoderForward(SHORT_SRC, SHORT_REAL, ids(["<bos>", "a", "dog"]), MODEL).logits }, why: "A padded source of 4 and a target of 3." },
    ],
    candidates: [
      { id: "v1", snippet: "encoder-decoder-v1", run: (a) => encoderDecoderV1(ns(a, 0), bs(a, 1), ns(a, 2)), bug: "Uses the raw source embeddings as memory: the encoder never runs, so the source words never see each other." },
      { id: "v2", snippet: "encoder-decoder-v2", run: (a) => encoderDecoderV2(ns(a, 0), bs(a, 1), ns(a, 2)), bug: null },
      { id: "v3", snippet: "encoder-decoder-v3", run: (a) => encoderDecoderV3(ns(a, 0), bs(a, 1), ns(a, 2)), bug: "Builds the cross mask as if every source token were real: the decoder attends to padding." },
    ],
  },
  "vocabulary-head": {
    prompt: "Three versions of predictNext(hidden, table): score the LAST hidden state against every embedding row (tied head) and return the best token's id.",
    cases: [
      { call: "predictNext([[1, 0], [0, 1]], [[1, 0], [0, 1], [0, 3]])", args: [[[1, 0], [0, 1]], [[1, 0], [0, 1], [0, 3]]], expected: { kind: "value", value: 2 }, why: "Last state [0, 1] → logits [0, 1, 3] → id 2." },
      { call: "predictNext(decoder output, E)", args: [DEC_ONLY.output, TABLE], expected: { kind: "value", value: argmax(DEC_ONLY.logits[3] ?? []) }, why: "The argmax of the library's last-position logits." },
      { call: "predictNext([[0, 1], [1, 0]], [[5, 0], [0, 1]])", args: [[[0, 1], [1, 0]], [[5, 0], [0, 1]]], expected: { kind: "value", value: 0 }, why: "Last state [1, 0] → logits [5, 0] → id 0." },
    ],
    candidates: [
      { id: "v1", snippet: "predict-next-v1", run: (a) => predictNextV1(m(a, 0), m(a, 1)), bug: "Reads the FIRST position (<bos>) instead of the last: every prefix predicts the same token." },
      { id: "v2", snippet: "predict-next-v2", run: (a) => predictNextV2(m(a, 0), m(a, 1)), bug: "Returns the largest logit's VALUE instead of its index: a score, not a token id." },
      { id: "v3", snippet: "predict-next-v3", run: (a) => predictNextV3(m(a, 0), m(a, 1)), bug: null },
    ],
  },
  testing: {
    prompt: "Three versions of decoderLayerParams(d, d_ff): the parameters of ONE encoder-decoder decoder layer (with biases and LayerNorm).",
    cases: [
      { call: "decoderLayerParams(768, 3072)", args: [768, 3072], expected: { kind: "value", value: layerParams(768, 3072, 12) }, why: "7,087,872 for the block + 2,362,368 cross-attention + 1,536 for its norm." },
      { call: "decoderLayerParams(8, 16)", args: [8, 16], expected: { kind: "value", value: layerParams(8, 16, 2) }, why: "The lesson model: 600 + 304 = 904." },
    ],
    candidates: [
      { id: "v1", snippet: "decoder-layer-params-v1", run: (a) => decoderLayerParamsV1(n(a, 0), n(a, 1)), bug: null },
      { id: "v2", snippet: "decoder-layer-params-v2", run: (a) => decoderLayerParamsV2(n(a, 0), n(a, 1)), bug: "Counts one attention sub-layer: forgets the cross-attention weights that only encoder-decoder layers have." },
      { id: "v3", snippet: "decoder-layer-params-v3", run: (a) => decoderLayerParamsV3(n(a, 0), n(a, 1)), bug: "Counts two norms: a decoder layer has three sub-layers, so three LayerNorms." },
    ],
  },
};
