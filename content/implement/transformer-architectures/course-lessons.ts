/**
 * Written content for the Transformer Architectures Implement lessons. Code is never written here:
 * lessons name snippets of the real source, and every worked example and code trace is computed by
 * lib/architectures on the synthetic model when this module loads. Inline `code` renders as code.
 */
import { AttentionError } from "../../../lib/attention/errors";
import { createCausalMask, createPaddingMask } from "../../../lib/attention/masks";
import { softmax } from "../../../lib/attention/softmax";
import { flags, num, row, shape } from "../../../lib/attention-course/runtime";
import { architectureParameterCount, type ArchitectureConfig } from "../../../lib/architectures/cost";
import { crossAttention, crossMask, decoderMask, decoderOnlyForward, describeModel, embedTokens, encoderDecoderForward, encoderForward, encoderMask, vocabularyProjection } from "../../../lib/architectures/architectures";
import type { TaCourseLessonId } from "../../../lib/architectures-course/registry";
import { createPositionalEncodingMatrix } from "../../../lib/positional/sinusoidal";
import { blockParameterCount } from "../../../lib/transformer/cost";
import { transformerArchitecturesLesson } from "../../lessons/transformer-architectures";
import type { TensorData } from "../../lessons/types";
import { CONFIG, EMBEDDINGS, EXAMPLE_SOURCE, EXAMPLE_SOURCE_REAL, EXAMPLE_TARGET, MODEL, VOCABULARY, ids } from "../../transformer-architectures/model-data";
import type { QuizQuestion, TraceTensor, TracedLessonContent } from "../types";

type Content = TracedLessonContent<TaCourseLessonId>;
const LEARN = "/learn/transformer-architectures";
const LAB = "/learn/transformer-architectures/experiment";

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

const SUB = "₀₁₂₃₄₅₆₇";
const labelled = (words: readonly string[]) => words.map((w, i) => `${w}${SUB[i] ?? ""}`);
const SRC_WORDS = [...EXAMPLE_SOURCE];
const TGT_WORDS = [...EXAMPLE_TARGET];
const SRC_LABELS = labelled(SRC_WORDS);
const TGT_LABELS = labelled(TGT_WORDS);
const D8 = Array.from({ length: 8 }, (_, i) => `d${i}`);
const VOCAB = [...VOCABULARY];
const SRC = ids(SRC_WORDS);
const TGT = ids(TGT_WORDS);
const REAL = EXAMPLE_SOURCE_REAL;
const bits = (m: readonly (readonly boolean[])[]) => m.map((r) => r.map((ok) => (ok ? 1 : 0)));
const tt = (name: string, values: readonly (readonly number[])[], rows: readonly string[], columns: readonly string[], extra: Partial<TraceTensor> = {}, digits = 3): TraceTensor => ({
  tensor: { name, values, rowLabels: rows, columnLabels: columns, digits } satisfies TensorData,
  ...extra,
});
const DECODER_LAYER = MODEL.decoder[0];
if (!DECODER_LAYER) throw new Error("The lesson model needs a decoder layer.");
const CROSS_W = DECODER_LAYER.crossAttention.weights;

const SUMMARY = describeModel(MODEL);
const X_TGT = embedTokens(TGT, EMBEDDINGS);
const POSITIONS = createPositionalEncodingMatrix(TGT.length, 8);
const ENC = encoderForward(SRC, REAL, MODEL);
const DEC = decoderOnlyForward(TGT, MODEL);
const ENC_DEC = encoderDecoderForward(SRC, REAL, TGT, MODEL);
const CROSS = crossAttention(X_TGT, ENC.output, CROSS_W, CONFIG, crossMask(TGT.length, REAL));
const LAYER = ENC_DEC.layers[0];
if (!LAYER) throw new Error("The lesson model needs a decoder layer.");
const top = (logits: readonly number[]) => {
  const p = softmax(logits);
  return [...p.keys()]
    .sort((a, b) => (p[b] ?? 0) - (p[a] ?? 0))
    .slice(0, 3)
    .map((i) => `${VOCAB[i] ?? "?"} ${num(p[i] ?? 0)}`)
    .join(", ");
};
const GPT2: ArchitectureConfig = { dModel: 768, heads: 12, dFf: 3072, ffn: "standard", norm: "layer", vocabSize: 50257, encoderLayers: 0, decoderLayers: 12, tiedEmbeddings: true };
const TINY: ArchitectureConfig = { dModel: 8, heads: 2, dFf: 16, ffn: "standard", norm: "layer", vocabSize: 12, encoderLayers: 2, decoderLayers: 2, tiedEmbeddings: true };
const fmt = (v: number) => v.toLocaleString("en-US");

const related = (section: string, lab: string, labLabel: string) => [
  { label: `Learn: ${transformerArchitecturesLesson.sections.find((s) => s.id === section)?.title ?? section}`, href: `${LEARN}#${section}` },
  { label: `Experiment: ${labLabel}`, href: `${LAB}#${lab}` },
];

// ── 1. Configuration ─────────────────────────────────────────────────────────

const CONFIGURATION: Content = {
  id: "configuration",
  objectives: ["Describe the three families with one model type.", "Check that every part of a model agrees on d_model before running it.", "Turn token ids into embeddings plus positions."],
  concept: [
    "`ArchitectureModel` holds an embedding table, encoder blocks, decoder-only blocks, encoder-decoder decoder layers, a final norm and an optional LM head. A BERT-style pass reads only `encoder`; a GPT-style pass only `decoderOnly`; an encoder-decoder pass reads `encoder` and `decoder`. Keeping them in one value lets the lab compare families on identical embeddings.",
    "`describeModel` walks every attention configuration and checks it against the table's width, then checks an untied head is [d_model × V]. Catching a mismatch here gives one clear message instead of a shape error deep inside the second layer. `embedTokens` then looks up one table row per id and adds the sinusoidal vector of its position, exactly once, before the first block.",
  ],
  connection: "The Learn lesson's “The original Transformer” section introduces the parts; the lab's family explorer shows the shapes each family's forward pass produces from the same embeddings.",
  formula: { caption: "Embedding a sequence", expression: "x_p = E[id_p] + PE(p)      [n] ids → [n × d_model]", where: [{ symbol: "E", meaning: "the embedding table, [V × d_model]" }, { symbol: "PE(p)", meaning: "the sinusoidal vector of position p (Module 04)" }] },
  shapes: [
    ["ids", "[n]", "whole numbers 0 … V − 1"],
    ["E", `[${SUMMARY.vocabSize} × ${SUMMARY.dModel}]`, "one row per vocabulary entry"],
    ["x", "[n × d_model]", "the first block's input"],
  ],
  diagram: { caption: "Every family starts the same way: ids → embeddings + positions.", highlight: ["embed"] },
  worked: [
    { label: "describeModel(MODEL)", working: "widths, heads, layers, head", result: `d_model ${SUMMARY.dModel}, V ${SUMMARY.vocabSize}, ${SUMMARY.heads} heads, ${SUMMARY.encoderLayers}/${SUMMARY.decoderOnlyLayers}/${SUMMARY.decoderLayers} layers, tied ${SUMMARY.tied}` },
    { label: "ids of <bos> a cat sat", working: "positions in the 12-word vocabulary", result: row(TGT) },
    { label: "E[“a”]", working: `row ${TGT[1]} of the table`, result: row(EMBEDDINGS.table[TGT[1] ?? 0] ?? []) },
    { label: "PE(1)", working: "sin / cos at position 1", result: row(POSITIONS[1] ?? []) },
    { label: "x₁ = E[“a”] + PE(1)", working: "element-wise", result: row(X_TGT[1] ?? []) },
    { label: "a block with d_model 4", working: "describeModel", result: errorText(() => describeModel({ ...MODEL, encoder: MODEL.encoder.map((b) => ({ ...b, attention: { ...b.attention, config: { dModel: 4, heads: 2 } } })) })) },
  ],
  trace: {
    snippet: "embed-tokens",
    caption: "embedTokens(<bos> a cat sat, EMBEDDINGS)",
    steps: [
      { line: 'const table = assertMatrix(embeddings.table, "The embedding table");', title: "Check the table", note: `A rectangular [${SUMMARY.vocabSize} × ${SUMMARY.dModel}] matrix of numbers.`, tensors: [], values: [{ label: "rows (V)", value: String(SUMMARY.vocabSize) }, { label: "columns (d_model)", value: String(SUMMARY.dModel) }] },
      { line: "if (!Number.isInteger(id) || id < 0 || id >= table.rows)", title: "Check every id", note: "Each id must name a row; 12 or −1 is refused.", tensors: [], values: [{ label: "ids", value: row(TGT) }] },
      { line: "const positions = createPositionalEncodingMatrix(ids.length, table.columns);", title: "Position vectors", note: "One sinusoidal row per position, d_model wide.", tensors: [tt("PE", POSITIONS, ["p0", "p1", "p2", "p3"], D8, { highlightRow: 1 })] },
      { line: "return ids.map((id, p) => (embeddings.table[id] ?? []).map((v, j) => v + (positions[p]?.[j] ?? 0)));", title: "Row lookup + position", note: "Row p of the result is E[id_p] + PE(p).", tensors: [tt("x", X_TGT, TGT_LABELS, D8, { highlightRow: 1 })] },
    ],
  },
  interpretation: "The same word at two positions gets two different vectors; without positions, attention could not tell word order apart.",
  code: [
    { snippet: "model-types", caption: "ArchitectureModel (lib/architectures/architectures.ts)" },
    { snippet: "describe-model", caption: "describeModel" },
    { snippet: "embed-tokens", caption: "embedTokens" },
  ],
  walkthrough: [
    { snippet: "model-types", line: "decoderOnly: readonly TransformerBlockParams[];", explanation: "GPT-style blocks are ordinary Module 06 blocks: attention, FFN, two norms." },
    { snippet: "model-types", line: "decoder: readonly DecoderLayerParams[];", explanation: "Encoder-decoder layers have a third sub-layer, cross-attention." },
    { snippet: "model-types", line: "outputWeights?: Matrix;", explanation: "Optional: when absent, the head reuses the embedding table (tied)." },
    { snippet: "describe-model", line: "const dModel = table.columns;", explanation: "The embedding width is the reference every block must match." },
    { snippet: "describe-model", line: 'if (config.dModel !== dModel) throw new AttentionError("shape-mismatch"', explanation: "A clear message naming the block, before any multiplication." },
    { snippet: "describe-model", line: "if (head.rows !== dModel || head.columns !== table.rows)", explanation: "An untied head maps d_model to one logit per vocabulary entry." },
    { snippet: "embed-tokens", line: "const positions = createPositionalEncodingMatrix(ids.length, table.columns);", explanation: "Reused from the positional-encoding module." },
  ],
  sharedCode: [],
  concepts: [
    { name: "readonly arrays of interfaces", why: "`readonly TransformerBlockParams[]` documents that a forward pass never changes the model." },
    { name: "forEach with an index", why: "`model.encoder.forEach((b, i) => check(…, `Encoder block ${i + 1}`))` puts the position in the error message." },
    { name: "Closures", why: "`check` captures `dModel` and writes `heads`, so one helper serves three kinds of layer." },
  ],
  complexity: { time: "describeModel: O(L) checks. embedTokens: O(n · d) additions (positions cost O(n · d) too).", auxiliary: "O(n · d) for the position matrix.", total: "O(n · d) returned; the table is an input and is not counted.", note: "Looking up a row is O(1): there is no one-hot matrix multiplication." },
  mistakes: [
    { mistake: "Indexing positions by token id", consequence: "Every “the” gets the same position wherever it appears." },
    { mistake: "Adding positions inside every block", consequence: "Position information is counted L times; the model differs from the one described." },
    { mistake: "Discovering a width mismatch in layer 2", consequence: "A confusing error far from the cause; check the configuration first." },
  ],
  related: related("original-transformer", "families", "Architecture families"),
  quiz: arrange([
    { question: "What does embedTokens return for 4 ids with d_model 8?", options: ["[4 × 8]", "[8 × 4]", "[4 × 12]", "[12 × 8]"], answer: 0, explanation: "One d_model row per token." },
    { question: "When is the LM head “tied”?", options: ["When outputWeights is absent and Eᵀ is used", "When it has a bias", "When it is trained", "When V = d_model"], answer: 0, explanation: "logits = h · Eᵀ." },
    { question: "Which part does a GPT-style forward pass read?", options: ["decoderOnly", "encoder", "decoder (with cross-attention)", "all three"], answer: 0, explanation: "Decoder-only models have no encoder." },
    { question: "Why validate the model before running it?", options: ["To report a mismatch clearly, before any computation", "To speed it up", "To train it", "It is required by softmax"], answer: 0, explanation: "Fail early with a clear message." },
  ]),
};

// ── 2. Encoder masks ─────────────────────────────────────────────────────────

const ENC_WEIGHTS = ENC.blocks[0]?.attention.heads[0]?.weights ?? [];
const ENCODER_MASKS: Content = {
  id: "encoder-masks",
  objectives: ["Build the encoder's bidirectional mask from padding flags.", "Explain why padding blocks key columns, not query rows.", "Show that padded content cannot change real outputs."],
  concept: [
    "An encoder reads the whole input at once, so every token may attend to every other real token, earlier or later. The only thing to block is padding: positions added so sequences in a batch have equal length. `encoderMask` repeats the padding flags for every query row: allowed[i][j] = real[j].",
    "A padded position still gets a query row (attention needs a rectangle), and its output is simply ignored downstream. What matters is that no real token ever reads a padded key, so whatever is written under <pad> cannot change a real token's result.",
  ],
  connection: "The Learn lesson's “Bidirectional attention” section draws this mask; the lab's mask explorer lets you toggle padding and watch the weights renormalise.",
  formula: { caption: "The encoder mask", expression: "allowed[i][j] = real[j]      M[i][j] = 0 if allowed, −∞ otherwise", where: [{ symbol: "real[j]", meaning: "false for a padding position" }, { symbol: "M", meaning: "added to the scores before softmax" }] },
  shapes: [
    ["real", "[n]", "padding flags"],
    ["mask", "[n × n]", "one row per query, one column per key"],
  ],
  diagram: { caption: "Masks decide which positions each token may read.", highlight: ["masks", "encoder"] },
  worked: [
    { label: "source", working: "the last position is padding", result: SRC_WORDS.join(" ") },
    { label: "real flags", working: "word ≠ <pad>", result: REAL.map((r) => (r ? "1" : "0")).join(" ") },
    { label: "encoderMask(real), row 0", working: "every real key", result: flags([ENC.mask[0] ?? []]) },
    { label: "block 1 weights, row 0", working: "softmax over 6 real keys", result: row(ENC_WEIGHTS[0] ?? []) },
    { label: "weight on <pad>, every row", working: "column 6", result: row(ENC_WEIGHTS.map((r) => r[6] ?? 0)) },
    { label: "encoderMask([])", working: "no positions", result: errorText(() => encoderMask([])) },
  ],
  trace: {
    snippet: "masks",
    caption: "encoderMask(real) for the example source",
    steps: [
      { line: "export function encoderMask(realTokens: readonly boolean[]): boolean[][] {", title: "Padding flags in", note: "One flag per source position.", tensors: [tt("real", [REAL.map((r) => (r ? 1 : 0))], ["real"], SRC_LABELS, {}, 0)] },
      { line: 'assertSequenceLength(realTokens.length, "The source");', title: "Check the length", note: "At least 1 and at most 512 positions.", tensors: [], values: [{ label: "n", value: String(REAL.length) }] },
      { line: "return createPaddingMask(realTokens, realTokens.length);", title: "Repeat for every query", note: "Column 6 (<pad>) is blocked in every row; nothing else is.", tensors: [tt("mask", bits(ENC.mask), SRC_LABELS, SRC_LABELS, { highlightColumn: 6 }, 0)] },
    ],
  },
  interpretation: "Bidirectional means row 0 already sees “mat₅”: an encoder's first token is informed by the whole sentence.",
  code: [
    { snippet: "masks", caption: "encoderMask, decoderMask, crossMask (lib/architectures/architectures.ts)" },
    { snippet: "createPaddingMask", caption: "createPaddingMask (lib/attention/masks.ts)" },
  ],
  walkthrough: [
    { snippet: "masks", line: "export function encoderMask(realTokens: readonly boolean[]): boolean[][] {", explanation: "Input: one boolean per position; output: an [n × n] boolean matrix." },
    { snippet: "masks", line: "return createPaddingMask(realTokens, realTokens.length);", explanation: "Queries = the same sequence, so the query count is n." },
    { snippet: "createPaddingMask", line: 'assertSequenceLength(keyPadding.length, "The padding mask");', explanation: "Reused validation from Module 05." },
    { snippet: "createPaddingMask", line: 'if (!keyPadding.every((entry) => typeof entry === "boolean")) {', explanation: "Refuses 0/1 numbers or strings: the mask is strictly boolean." },
    { snippet: "createPaddingMask", line: "return Array.from({ length: queryCount }, () => [...keyPadding]);", explanation: "A fresh copy per row, so rows never share an array." },
  ],
  sharedCode: [],
  concepts: [
    { name: "Array.from with a length", why: "`Array.from({ length: n }, () => …)` builds n independent rows." },
    { name: "Spread copies", why: "`[...keyPadding]` gives each row its own array; mutating one row cannot affect another." },
    { name: "Booleans, not numbers", why: "true = may attend. The −∞ bias is derived later, so masks stay readable and combinable." },
  ],
  complexity: { time: "O(n²) to fill the mask.", auxiliary: "O(1) beyond the result.", total: "O(n²) for the returned mask.", note: "Real implementations broadcast a [1 × n] padding vector instead of materialising n² entries." },
  mistakes: [
    { mistake: "Masking query rows instead of key columns", consequence: "Real tokens still read the padding." },
    { mistake: "Adding a causal condition to the encoder", consequence: "The encoder loses its bidirectional context." },
    { mistake: "Forgetting padding altogether", consequence: "Outputs depend on how much padding the batch needed." },
  ],
  related: related("bidirectional-attention", "masks", "Attention masks"),
  quiz: arrange([
    { question: "encoderMask([true, false]) row 0 is…", options: ["[true, false]", "[true, true]", "[false, false]", "[true]"], answer: 0, explanation: "The padded key is blocked." },
    { question: "May encoder token 0 attend to token 5?", options: ["Yes, if token 5 is real", "No, it is later", "Only in the last layer", "Only with cross-attention"], answer: 0, explanation: "Encoders are bidirectional." },
    { question: "What happens to a padded position's own output?", options: ["It is computed but ignored", "It is NaN", "It is removed from the matrix", "It equals the <pad> embedding"], answer: 0, explanation: "It still has a query row." },
    { question: "What weight does a blocked key get after softmax?", options: ["Exactly 0", "A small positive number", "−∞", "1 / n"], answer: 0, explanation: "e^(−∞) = 0." },
  ]),
};

// ── 3. Causal masks ──────────────────────────────────────────────────────────

const CAUSAL = createCausalMask(4);
const DEC_WEIGHTS = DEC.blocks[0]?.attention.heads[0]?.weights ?? [];
const CHANGED = decoderOnlyForward(ids(["<bos>", "a", "cat", "ran"]), MODEL);
const CAUSAL_MASKS: Content = {
  id: "causal-masks",
  objectives: ["Build the decoder's causal mask, combined with padding.", "Count the allowed pairs.", "Verify causal isolation: later tokens never change earlier outputs."],
  concept: [
    "A decoder predicts token i + 1 from tokens 0 … i, so position i must not read later positions — otherwise training would let it copy the answer. The causal mask allows keys j ≤ i: a lower triangle including the diagonal, n(n + 1)/2 pairs.",
    "`decoderMask` combines the causal pattern with the padding pattern by an element-wise AND. The test that matters is behavioural: change the last token and every earlier position's output must stay exactly the same, in every layer.",
  ],
  connection: "The Learn lesson's “Causal attention” section explains why; the lab's mask explorer shows the triangle, and the decoder explorer lets you change the last token and watch earlier predictions stay put.",
  formula: { caption: "The causal mask", expression: "allowed[i][j] = (j ≤ i) ∧ real[j]", where: [{ symbol: "j ≤ i", meaning: "itself and earlier positions" }, { symbol: "∧", meaning: "AND with the padding pattern" }] },
  shapes: [
    ["real", "[n]", "padding flags (all true in a single prompt)"],
    ["mask", "[n × n]", "lower-triangular"],
  ],
  diagram: { caption: "The causal mask turns a block into a decoder block.", highlight: ["masks", "decoder-only"] },
  worked: [
    { label: "createCausalMask(4)", working: "j ≤ i", result: flags(CAUSAL) },
    { label: "allowed pairs", working: "1 + 2 + 3 + 4", result: String(CAUSAL.flat().filter(Boolean).length) },
    { label: "decoderMask([1, 1, 0])", working: "causal ∧ padding", result: flags(decoderMask([true, true, false])) },
    { label: "block 1 weights, row 0", working: "<bos> sees only itself", result: row(DEC_WEIGHTS[0] ?? []) },
    { label: "logits at 0–2, “sat” → “ran”", working: "max |difference|", result: num(Math.max(...CHANGED.logits.slice(0, 3).flatMap((r, i) => r.map((v, j) => Math.abs(v - (DEC.logits[i]?.[j] ?? 0)))))) },
    { label: "decoderMask([])", working: "no positions", result: errorText(() => decoderMask([])) },
  ],
  trace: {
    snippet: "masks",
    caption: "decoderMask([true, true, true, true])",
    steps: [
      { line: "export function decoderMask(realTokens: readonly boolean[]): boolean[][] {", title: "Padding flags in", note: "A prompt has no padding: all true.", tensors: [], values: [{ label: "real", value: "1 1 1 1" }] },
      { line: "createCausalMask(realTokens.length)", title: "The causal triangle", note: "j ≤ i.", tensors: [tt("causal", bits(CAUSAL), TGT_LABELS, TGT_LABELS, { highlightRow: 1 }, 0)] },
      { line: "createPaddingMask(realTokens, realTokens.length));", title: "The padding pattern", note: "All allowed here.", tensors: [tt("padding", bits(createPaddingMask([true, true, true, true], 4)), TGT_LABELS, TGT_LABELS, {}, 0)] },
      { line: "return combineMasks(", title: "AND them", note: "The result equals the triangle; the first block's weights follow it exactly.", tensors: [tt("mask", bits(decoderMask([true, true, true, true])), TGT_LABELS, TGT_LABELS, {}, 0), tt("block 1 weights (head 1)", DEC_WEIGHTS, TGT_LABELS, TGT_LABELS, { highlightRow: 1 })] },
    ],
  },
  interpretation: "Zeros above the diagonal are exact, not small: masked keys get e^(−∞) = 0, which is what makes causal isolation exact too.",
  code: [
    { snippet: "masks", caption: "decoderMask (lib/architectures/architectures.ts)" },
    { snippet: "createCausalMask", caption: "createCausalMask (lib/attention/masks.ts)" },
    { snippet: "combineMasks", caption: "combineMasks" },
  ],
  walkthrough: [
    { snippet: "masks", line: 'assertSequenceLength(realTokens.length, "The target");', explanation: "The same limits as every other sequence." },
    { snippet: "masks", line: "return combineMasks(createCausalMask(realTokens.length), createPaddingMask(realTokens, realTokens.length));", explanation: "Two simple masks combined, rather than one complicated condition." },
    { snippet: "createCausalMask", line: "Array.from({ length: sequenceLength }, (_, j) => j <= i)", explanation: "≤, not <: a token always sees itself, so no row is empty." },
    { snippet: "combineMasks", line: "const [first, ...rest] = masks;", explanation: "Rest parameters: any number of masks of the same shape." },
    { snippet: "combineMasks", line: "if (!first) throw new AttentionError(\"invalid-mask\", \"Give at least one mask to combine.\");", explanation: "An empty call is refused rather than returning an empty matrix." },
  ],
  sharedCode: [],
  concepts: [
    { name: "Rest parameters", why: "`combineMasks(...masks)` takes any number of masks." },
    { name: "Composition", why: "Causal ∧ padding ∧ window: each pattern is one tested function." },
    { name: "Behavioural tests", why: "Causal isolation is checked by changing a later token and comparing earlier outputs within 1e-12." },
  ],
  complexity: { time: "O(n²) per mask, three masks.", auxiliary: "O(n²) for the two masks being combined.", total: "O(n²) returned.", note: "Attention with this mask still costs O(n² · d); the mask only zeroes half the weights." },
  mistakes: [
    { mistake: "j < i", consequence: "Row 0 has no allowed key: softmax over nothing." },
    { mistake: "j ≥ i", consequence: "Each token reads the future: training leaks the answer." },
    { mistake: "A causal mask in cross-attention", consequence: "The decoder could not see the end of the source." },
  ],
  related: related("causal-attention", "masks", "Attention masks"),
  quiz: arrange([
    { question: "How many pairs does a causal mask allow for n = 5?", options: ["15", "25", "10", "5"], answer: 0, explanation: "5 · 6 / 2." },
    { question: "Row 0 of a causal mask allows…", options: ["only key 0", "no keys", "all keys", "only the last key"], answer: 0, explanation: "j ≤ 0." },
    { question: "Changing token 3 of 4 changes which logits?", options: ["Only position 3's", "All positions'", "Positions 0–2", "None"], answer: 0, explanation: "Causal isolation." },
    { question: "How are causal and padding masks combined?", options: ["Element-wise AND", "OR", "Addition of booleans", "Matrix product"], answer: 0, explanation: "Allowed only if both allow." },
  ]),
};

// ── 4. Cross-attention ───────────────────────────────────────────────────────

const CROSS_ATTENTION: Content = {
  id: "cross-attention",
  objectives: ["Implement multi-head cross-attention: Q from the decoder, K and V from the encoder.", "Handle source and target sequences of different lengths.", "Mask padded source tokens."],
  concept: [
    "Cross-attention is the same scaled dot-product attention with two inputs. Queries come from the decoder states [n_t × d]; keys and values come from the encoder output [n_s × d]. Scores are [n_t × n_s]: each target position asks a question of every source position. Nothing requires n_t = n_s.",
    "Its mask is [n_t × n_s] and usually blocks only padded source tokens; there is no causal part, because the whole source is known before decoding starts. A decoder-only model has no cross-attention at all: there is no encoder output to read.",
  ],
  connection: "The Learn lesson's “Cross-attention” section draws the two inputs; the lab's cross-attention explorer lets you change source and target independently and see each target token's weights over the source.",
  formula: { caption: "Cross-attention", expression: "Q = Y·W_Q   K = M·W_K   V = M·W_V\nCrossAttn(Y, M) = softmax(Q·Kᵀ / √d_k + mask)·V", where: [{ symbol: "Y", meaning: "decoder states [n_t × d_model]" }, { symbol: "M", meaning: "encoder output (memory) [n_s × d_model]" }] },
  shapes: [
    ["Y / M", "[n_t × d] / [n_s × d]", "decoder states, encoder output"],
    ["Q / K, V", "[n_t × h·d_k] / [n_s × h·d_k]", "per head split into h slices"],
    ["weights", "[n_t × n_s] per head", "target rows over source columns"],
    ["output", "[n_t × d_model]", "added to the decoder's stream"],
  ],
  diagram: { caption: "Cross-attention connects the encoder to every decoder layer.", highlight: ["cross"] },
  worked: [
    { label: "decoder states Y", working: "<bos> a cat sat, embedded", result: shape(X_TGT) },
    { label: "memory M", working: "encoder output", result: shape(ENC.output) },
    { label: "Q / K / V", working: "Y·W_Q, M·W_K, M·W_V", result: `${shape(CROSS.query)} / ${shape(CROSS.key)} / ${shape(CROSS.value)}` },
    { label: "head 1 weights, row “a₁”", working: "over 7 source tokens", result: row(CROSS.heads[0]?.weights[1] ?? []) },
    { label: "output", working: "concat heads · W_O", result: shape(CROSS.output) },
    { label: "Y with 2 columns", working: "widths must be d_model", result: errorText(() => crossAttention([[1, 2]], ENC.output, CROSS_W, CONFIG)) },
  ],
  trace: {
    snippet: "cross-attention",
    caption: "crossAttention(Y, M, W, config, crossMask(4, real))",
    steps: [
      { line: "const query = linearProjection(decoderStates, weights.wq, weights.bq);", title: "Queries from the decoder", note: "Four target rows.", tensors: [tt("Q", CROSS.query, TGT_LABELS, D8, { groupWidth: 4 })] },
      { line: "const key = linearProjection(encoderStates, weights.wk, weights.bk);", title: "Keys from the encoder", note: "Seven source rows, including <pad>.", tensors: [tt("K", CROSS.key, SRC_LABELS, D8, { groupWidth: 4, highlightRow: 6 })] },
      { line: "const value = linearProjection(encoderStates, weights.wv, weights.bv);", title: "Values from the encoder", note: "What each source token contributes.", tensors: [tt("V", CROSS.value, SRC_LABELS, D8, { groupWidth: 4 })] },
      { line: "const heads = qs.map((q, h) => scaledDotProductAttention(q, ks[h] ?? [], vs[h] ?? [], mask ? { mask } : {}));", title: "Per-head attention", note: "[4 × 7] weights; column 6 is exactly 0.", tensors: [tt("head 1 weights", CROSS.heads[0]?.weights ?? [], TGT_LABELS, SRC_LABELS, { highlightColumn: 6 })] },
      { line: "return { query, key, value, heads, concatenated, output: linearProjection(concatenated, weights.wo, weights.bo) };", title: "Concatenate and project", note: "Back to the decoder's width.", tensors: [tt("output", CROSS.output, TGT_LABELS, D8)] },
    ],
  },
  interpretation: "K and V do not depend on the decoder at all: in generation they are computed once per source and reused at every step.",
  code: [{ snippet: "cross-attention", caption: "crossAttention (lib/architectures/architectures.ts)" }],
  walkthrough: [
    { snippet: "cross-attention", line: "if (target.columns !== resolved.dModel || source.columns !== resolved.dModel) {", explanation: "Lengths may differ; widths may not." },
    { snippet: "cross-attention", line: "const query = linearProjection(decoderStates, weights.wq, weights.bq);", explanation: "The only line that reads the decoder." },
    { snippet: "cross-attention", line: "const key = linearProjection(encoderStates, weights.wk, weights.bk);", explanation: "Keys and values read the encoder." },
    { snippet: "cross-attention", line: "const qs = splitHeads(query, resolved.heads);", explanation: "Module 05's head split: [n × h·d_k] → h × [n × d_k]." },
    { snippet: "cross-attention", line: "const concatenated = concatenateHeads(heads.map((head) => head.output));", explanation: "Each head's [n_t × d_v] side by side." },
  ],
  sharedCode: [],
  concepts: [
    { name: "Reusing a general function", why: "`scaledDotProductAttention` never assumed Q and K come from the same sequence, so cross-attention needs no new attention code." },
    { name: "Conditional object spread", why: "`mask ? { mask } : {}` passes the option only when given, satisfying exactOptionalPropertyTypes." },
    { name: "Results with intermediates", why: "Returning Q, K, V and each head lets tests check where each came from." },
  ],
  complexity: { time: "O(n_t · d² + n_s · d² + n_t · n_s · d).", auxiliary: "O(n_s · d + h · n_t · n_s) for K, V and the weights.", total: "O(n_t · d + n_s · d + h · n_t · n_s) including the returned intermediates.", note: "With n_t = n_s = n this is ordinary attention's O(n²·d)." },
  mistakes: [
    { mistake: "K and V from the decoder", consequence: "Self-attention: the source is never read." },
    { mistake: "Q from the encoder", consequence: "One output row per source token: the wrong length for the decoder." },
    { mistake: "A causal mask over the source", consequence: "Early target positions could not see the end of the source." },
  ],
  related: related("cross-attention", "cross", "Cross-attention"),
  quiz: arrange([
    { question: "Target of 4, source of 7: the weights are…", options: ["[4 × 7]", "[7 × 4]", "[4 × 4]", "[7 × 7]"], answer: 0, explanation: "Target rows, source columns." },
    { question: "Where do the keys come from?", options: ["The encoder output", "The decoder states", "The embeddings", "The LM head"], answer: 0, explanation: "K, V from memory." },
    { question: "Does GPT-2 have cross-attention?", options: ["No: there is no encoder", "Yes, in every block", "Only in the last block", "Only during training"], answer: 0, explanation: "Decoder-only." },
    { question: "What does the cross-attention mask usually block?", options: ["Padded source tokens", "Future target tokens", "Nothing ever", "The diagonal"], answer: 0, explanation: "No causal part." },
  ]),
};

// ── 5. Encoder stack ─────────────────────────────────────────────────────────

const ENCODER_STACK: Content = {
  id: "encoder-stack",
  objectives: ["Run N encoder blocks with the padding mask.", "Apply the final norm of a Pre-LN stack.", "Explain what the encoder output is used for."],
  concept: [
    "An encoder-only model (BERT) is a stack of Module 06 blocks with the bidirectional mask: each block reads the previous block's output, and in a Pre-LN stack a final LayerNorm follows the last block. The result is one contextual vector per token.",
    "That output feeds a task head — masked-token prediction during pre-training, a classifier on a [CLS] position, or a span predictor — or, in an encoder-decoder model, every decoder layer's cross-attention.",
  ],
  connection: "The Learn lesson's “Encoder stack” and “Encoder-only models” sections; the lab's encoder explorer shows each block's output and attention for any source you type.",
  formula: { caption: "An encoder stack (Pre-LN)", expression: "h⁰ = embed(ids)\nhˡ = Block_l(hˡ⁻¹; mask = encoderMask(real))\nout = LN(h^L)", where: [{ symbol: "Block_l", meaning: "transformerBlock from Module 06" }, { symbol: "L", meaning: "the number of encoder blocks" }] },
  shapes: [
    ["ids, real", "[n_s], [n_s]", "tokens and padding flags"],
    ["each block", "[n_s × d] → [n_s × d]", "same shape in and out"],
    ["output (memory)", "[n_s × d_model]", "one vector per source token"],
  ],
  diagram: { caption: "The encoder turns the source into memory.", highlight: ["encoder"] },
  worked: [
    { label: "input, token 0", working: "E[the] + PE(0)", result: row(ENC.input[0] ?? []) },
    { label: "block 1, token 0", working: "bidirectional attention + FFN", result: row(ENC.layers[0]?.[0] ?? []) },
    { label: "block 2, token 0", working: "", result: row(ENC.layers[1]?.[0] ?? []) },
    { label: "final norm, token 0", working: "mean 0, variance ≈ 1", result: row(ENC.output[0] ?? []) },
    { label: "output shape", working: "", result: shape(ENC.output) },
    { label: "3 flags for 7 tokens", working: "", result: errorText(() => encoderForward(SRC, [true, true, true], MODEL)) },
  ],
  trace: {
    snippet: "encoder-forward",
    caption: "encoderForward(the cat sat on the mat <pad>)",
    steps: [
      { line: "const mask = encoderMask(realTokens);", title: "Build the mask once", note: "Shared by every block.", tensors: [tt("mask", bits(ENC.mask), SRC_LABELS, SRC_LABELS, { highlightColumn: 6 }, 0)] },
      { line: "const input = embedTokens(ids, model.embeddings);", title: "Embed", note: "Rows of the table plus positions.", tensors: [tt("input", ENC.input, SRC_LABELS, D8)] },
      { line: "const block = transformerBlock(stream, params, model.arrangement, { mask });", title: "Block 1, then block 2", note: "Each block reads the stream left by the previous one.", tensors: [tt("block 1", ENC.layers[0] ?? [], SRC_LABELS, D8), tt("block 2", ENC.layers[1] ?? [], SRC_LABELS, D8)] },
      { line: 'const output = model.arrangement === "pre" ? applyNorm(stream, model.finalNorm).output : stream;', title: "Final norm (Pre-LN)", note: "Post-LN blocks already end with a norm, so none is added there.", tensors: [tt("output", ENC.output, SRC_LABELS, D8, { highlightRow: 0 })] },
    ],
  },
  interpretation: "The padded row has an output too; downstream code ignores it, and cross-attention's mask never reads it.",
  code: [{ snippet: "encoder-forward", caption: "encoderForward (lib/architectures/architectures.ts)" }],
  walkthrough: [
    { snippet: "encoder-forward", line: 'if (realTokens.length !== ids.length) throw new AttentionError("invalid-mask"', explanation: "One flag per token, checked first." },
    { snippet: "encoder-forward", line: "let stream: number[][] = input;", explanation: "The residual stream, replaced by each block's output." },
    { snippet: "encoder-forward", line: "for (const params of model.encoder) {", explanation: "Only the encoder blocks: this function ignores the decoder parts." },
    { snippet: "encoder-forward", line: "stream = block.output;", explanation: "Chaining: forgetting this line would feed x to every block." },
    { snippet: "encoder-forward", line: "return { input, layers: blocks.map((b) => b.output), output, blocks, mask };", explanation: "Intermediates are returned for the lab and the tests." },
  ],
  sharedCode: [{ snippet: "applyNorm", caption: "applyNorm (lib/transformer/block.ts)" }],
  concepts: [
    { name: "for … of with reassignment", why: "A short ordered pipeline reads more clearly as a loop than as reduce." },
    { name: "Discriminated arrangement", why: "`model.arrangement === \"pre\"` decides whether a final norm exists." },
    { name: "Reuse", why: "The block is Module 06's `transformerBlock`, unchanged; only the mask is new." },
  ],
  complexity: { time: "O(L · (n_s² · d + n_s · d · d_ff)).", auxiliary: "O(L · n_s · d + L · h · n_s²) for the kept intermediates.", total: "The same, plus O(n_s · d) for the output.", note: "Keeping every layer is for teaching; an inference engine keeps only the stream." },
  mistakes: [
    { mistake: "Feeding x to every block", consequence: "Only the last block's work survives." },
    { mistake: "Using the causal mask", consequence: "A decoder, not an encoder." },
    { mistake: "Adding a final norm after Post-LN blocks", consequence: "A different model from the one described." },
  ],
  related: related("encoder-stack", "encoder", "Encoder stack"),
  quiz: arrange([
    { question: "The encoder output for 7 tokens with d_model 8 is…", options: ["[7 × 8]", "[8 × 7]", "[7 × 12]", "[1 × 8]"], answer: 0, explanation: "One vector per token." },
    { question: "When is a final norm applied?", options: ["Pre-LN stacks", "Post-LN stacks", "Always", "Never"], answer: 0, explanation: "Post-LN blocks end in a norm already." },
    { question: "Which mask does BERT use?", options: ["Bidirectional (padding only)", "Causal", "Cross", "Sliding window"], answer: 0, explanation: "Encoder-only." },
    { question: "In an encoder-decoder model the encoder output is read by…", options: ["Every decoder layer's cross-attention", "Only the first decoder layer", "The LM head", "The embeddings"], answer: 0, explanation: "Memory for every layer." },
  ]),
};

// ── 6. Decoder-only ──────────────────────────────────────────────────────────

const DECODER_ONLY: Content = {
  id: "decoder-only",
  objectives: ["Run a GPT-style stack: causal blocks, final norm, LM head.", "Explain why a decoder-only block has no cross-attention.", "Read a next-token distribution at every position."],
  concept: [
    "A decoder-only model (GPT, LLaMA) is a stack of blocks with the causal mask, a final norm and a vocabulary head. Each block has self-attention and an FFN — the same parts as an encoder block. The mask alone makes it a decoder.",
    "In one forward pass over n tokens the model produces n next-token distributions: position i's logits predict token i + 1. Training scores all of them at once; generation uses only the last one, appends a token, and repeats (Module 08).",
  ],
  connection: "The Learn lesson's “Decoder stack” and “Decoder-only models” sections; the lab's decoder explorer shows the top predictions at each position and that changing a later token leaves earlier predictions unchanged.",
  formula: { caption: "A decoder-only stack (Pre-LN)", expression: "hˡ = Block_l(hˡ⁻¹; mask = causal)\nlogits = LN(h^L) · Eᵀ      [n × V]", where: [{ symbol: "Eᵀ", meaning: "the tied head: the embedding table transposed" }] },
  shapes: [
    ["ids", "[n]", "the prefix, starting with <bos>"],
    ["output", "[n × d_model]", "after the final norm"],
    ["logits", `[n × ${SUMMARY.vocabSize}]`, "a next-token score per vocabulary entry per position"],
  ],
  diagram: { caption: "GPT-style: causal blocks, no cross-attention.", highlight: ["decoder-only", "head"] },
  worked: [
    { label: "prefix", working: "", result: TGT_WORDS.join(" ") },
    { label: "mask", working: "causal over 4", result: flags(DEC.mask) },
    { label: "logits shape", working: "", result: shape(DEC.logits) },
    { label: "top 3 after “sat”", working: "softmax of the last row (synthetic weights)", result: top(DEC.logits[3] ?? []) },
    { label: "top 3 after <bos>", working: "position 0 sees only <bos>", result: top(DEC.logits[0] ?? []) },
    { label: "id 99", working: "", result: errorText(() => decoderOnlyForward([99], MODEL)) },
  ],
  trace: {
    snippet: "decoder-only-forward",
    caption: "decoderOnlyForward(<bos> a cat sat)",
    steps: [
      { line: "const mask = decoderMask(ids.map(() => true));", title: "Causal mask", note: "A single prompt has no padding.", tensors: [tt("mask", bits(DEC.mask), TGT_LABELS, TGT_LABELS, {}, 0)] },
      { line: "const block = transformerBlock(stream, params, model.arrangement, { mask });", title: "Causal blocks", note: "Attention weights above the diagonal are exactly 0.", tensors: [tt("block 1 weights (head 1)", DEC_WEIGHTS, TGT_LABELS, TGT_LABELS), tt("block 2", DEC.layers[1] ?? [], TGT_LABELS, D8)] },
      { line: 'const output = model.arrangement === "pre" ? applyNorm(stream, model.finalNorm).output : stream;', title: "Final norm", note: "Pre-LN: the stream is normalised once at the end.", tensors: [tt("output", DEC.output, TGT_LABELS, D8)] },
      { line: "logits: vocabularyProjection(output, model)", title: "LM head", note: "One score per vocabulary word at each position.", tensors: [tt("logits", DEC.logits, TGT_LABELS, VOCAB, { highlightRow: 3 }, 2)] },
    ],
  },
  interpretation: "Every row of the logits is a prediction; with synthetic weights the predictions are arbitrary, but their dependencies — row i only on tokens 0 … i — are exact.",
  code: [{ snippet: "decoder-only-forward", caption: "decoderOnlyForward (lib/architectures/architectures.ts)" }],
  walkthrough: [
    { snippet: "decoder-only-forward", line: "const mask = decoderMask(ids.map(() => true));", explanation: "The only difference from the encoder: the mask." },
    { snippet: "decoder-only-forward", line: "const input = embedTokens(ids, model.embeddings);", explanation: "The same embedding as every family." },
    { snippet: "decoder-only-forward", line: "for (const params of model.decoderOnly) {", explanation: "Plain blocks; there is no memory argument anywhere." },
    { snippet: "decoder-only-forward", line: "stream = block.output;", explanation: "The residual stream flows on." },
    { snippet: "decoder-only-forward", line: "return { input, layers: blocks.map((b) => b.output), output, blocks, logits: vocabularyProjection(output, model), mask };", explanation: "Logits for every position, not only the last." },
  ],
  sharedCode: [],
  concepts: [
    { name: "Same block, different mask", why: "Encoder and decoder-only blocks share one type; behaviour comes from the option passed." },
    { name: "Arrays of predictions", why: "`logits[i]` is the distribution for token i + 1, so training needs one pass per sequence." },
    { name: "Arrow functions as mappers", why: "`ids.map(() => true)` builds all-true flags of the right length." },
  ],
  complexity: { time: "O(L · (n² · d + n · d · d_ff) + n · d · V).", auxiliary: "O(L · n · d + L · h · n²) for the kept intermediates.", total: "Plus O(n · V) for the logits.", note: "With V = 50,257 the head can cost more than a block for short sequences." },
  mistakes: [
    { mistake: "No mask", consequence: "Each position sees the token it should predict." },
    { mistake: "Forgetting the final norm (Pre-LN)", consequence: "The head reads un-normalised states." },
    { mistake: "Adding cross-attention", consequence: "There is no encoder output to attend to." },
  ],
  related: related("decoder-only", "decoder", "Decoder-only stack"),
  quiz: arrange([
    { question: "A decoder-only pass over 4 tokens with V = 12 gives logits of shape…", options: ["[4 × 12]", "[1 × 12]", "[12 × 4]", "[4 × 8]"], answer: 0, explanation: "One distribution per position." },
    { question: "What makes a block a decoder block?", options: ["The causal mask", "Cross-attention", "A bigger FFN", "RMSNorm"], answer: 0, explanation: "Same parts, different mask." },
    { question: "Position 2's logits predict…", options: ["token 3", "token 2", "token 1", "the last token"], answer: 0, explanation: "The next token." },
    { question: "During generation, which logits are used?", options: ["The last position's", "All positions'", "The first position's", "The mean"], answer: 0, explanation: "Earlier ones are already known." },
  ]),
};

// ── 7. Decoder layer ─────────────────────────────────────────────────────────

const DECODER_LAYER_LESSON: Content = {
  id: "decoder-layer",
  objectives: ["Implement the original Transformer's decoder layer with three sub-layers.", "Place the norms and residuals for Pre-LN and Post-LN.", "Explain the order: self-attention, then cross-attention, then FFN."],
  concept: [
    "An encoder-decoder decoder layer has three sub-layers, each with a norm and a residual: causal self-attention over the target, cross-attention from the target to the encoder output, and an FFN. Pre-LN normalises each sub-layer's input; Post-LN normalises after each addition, as in the 2017 paper.",
    "The order matters: self-attention first lets each target position gather what has been generated so far, so its cross-attention query asks about the source with that context. Swapping them gives a different (and weaker) model.",
  ],
  connection: "The Learn lesson's “Decoder stack” section draws the three sub-layers; the lab's encoder-decoder explorer shows each sub-layer's output for a chosen layer and position.",
  formula: { caption: "Pre-LN decoder layer", expression: "a = y + SelfAttn(N₁(y))\nb = a + CrossAttn(N₂(a), memory)\nout = b + FFN(N₃(b))", where: [{ symbol: "N₁, N₂, N₃", meaning: "three norms (LayerNorm here)" }, { symbol: "memory", meaning: "the encoder output" }] },
  shapes: [
    ["y", "[n_t × d]", "target stream"],
    ["memory", "[n_s × d]", "encoder output"],
    ["self / cross weights", "[n_t × n_t] / [n_t × n_s]", "per head"],
    ["out", "[n_t × d]", "to the next layer"],
  ],
  diagram: { caption: "Three sub-layers per decoder layer.", highlight: ["decoder-layer", "cross"] },
  worked: [
    { label: "after self-attention, “sat₃”", working: "a = y + SelfAttn(N₁(y))", result: row(LAYER.afterSelf[3] ?? []) },
    { label: "after cross-attention", working: "b = a + CrossAttn(N₂(a), M)", result: row(LAYER.afterCross[3] ?? []) },
    { label: "after FFN", working: "out = b + FFN(N₃(b))", result: row(LAYER.output[3] ?? []) },
    { label: "norms recorded", working: "one per sub-layer", result: String(LAYER.norms.length) },
    { label: "cross weights, “sat₃”, head 1", working: "over the source", result: row(LAYER.cross.heads[0]?.weights[3] ?? []) },
  ],
  trace: {
    snippet: "decoder-layer",
    caption: "decoderLayer(y, memory, params, \"pre\", masks), layer 1 of the example",
    steps: [
      { line: "const self = selfAttend(norm(target, params.norm1));", title: "Causal self-attention", note: "Over the target only.", tensors: [tt("self weights (head 1)", LAYER.self.heads[0]?.weights ?? [], TGT_LABELS, TGT_LABELS)] },
      { line: "const afterSelf = addResidual(target, self.output);", title: "Residual 1", note: "", tensors: [tt("a", LAYER.afterSelf, TGT_LABELS, D8)] },
      { line: "const cross = crossAttention(norm(afterSelf, params.norm2), memory, params.crossAttention.weights, params.crossAttention.config, masks.cross);", title: "Cross-attention", note: "Queries from a, keys and values from the memory.", tensors: [tt("cross weights (head 1)", LAYER.cross.heads[0]?.weights ?? [], TGT_LABELS, SRC_LABELS, { highlightColumn: 6 })] },
      { line: "const afterCross = addResidual(afterSelf, cross.output);", title: "Residual 2", note: "", tensors: [tt("b", LAYER.afterCross, TGT_LABELS, D8)] },
      { line: "return { afterSelf, self, afterCross, cross, ffn, norms, output: addResidual(afterCross, ffn.output) };", title: "FFN and residual 3", note: "", tensors: [tt("out", LAYER.output, TGT_LABELS, D8)] },
    ],
  },
  interpretation: "Each residual adds a sub-layer's update to the stream; removing one would discard everything computed before it.",
  code: [{ snippet: "decoder-layer", caption: "decoderLayer (lib/architectures/architectures.ts)" }],
  walkthrough: [
    { snippet: "decoder-layer", line: "selfAttention: { weights: MultiHeadWeights; config: MultiHeadConfig };", explanation: "Two separate attention weight sets: self and cross never share." },
    { snippet: "decoder-layer", line: "const norms: NormResult[] = [];", explanation: "Each norm's statistics are kept for inspection." },
    { snippet: "decoder-layer", line: 'if (arrangement === "pre") {', explanation: "The two arrangements differ only in where `norm` is applied." },
    { snippet: "decoder-layer", line: "const ffn = applyFeedForward(norm(afterCross, params.norm3), params.ffn);", explanation: "Standard FFN or SwiGLU, from Module 06." },
    { snippet: "decoder-layer", line: "const afterSelf = norm(addResidual(target, self.output), params.norm1);", explanation: "Post-LN: add first, then normalise (the 2017 layout)." },
  ],
  sharedCode: [],
  concepts: [
    { name: "Local helper closures", why: "`selfAttend` and `norm` capture the parameters, keeping each line close to the formula." },
    { name: "Pushing to a local array", why: "`norms.push(result)` records each norm in order without changing any input." },
    { name: "Two code paths, one result type", why: "Both arrangements return the same `DecoderLayerResult`, so callers do not care which ran." },
  ],
  complexity: { time: "O(n_t² · d + n_t · n_s · d + (n_t + n_s) · d² + n_t · d · d_ff).", auxiliary: "O(n_t · d + n_s · d + h · (n_t² + n_t · n_s)) for intermediates.", total: "Plus O(n_t · d) for the output.", note: "The K and V of cross-attention depend only on the memory and could be cached across layers' calls." },
  mistakes: [
    { mistake: "No residual around cross-attention", consequence: "Self-attention's result is lost." },
    { mistake: "Cross-attention before self-attention", consequence: "Queries lack the target context." },
    { mistake: "Sharing one norm between sub-layers", consequence: "Fewer parameters than the described model; different results once γ, β are trained." },
  ],
  related: related("decoder-stack", "enc-dec", "Encoder-decoder"),
  quiz: arrange([
    { question: "How many norms does a decoder layer have?", options: ["3", "2", "1", "4"], answer: 0, explanation: "One per sub-layer." },
    { question: "In Pre-LN, cross-attention reads…", options: ["N₂(a) as queries and the memory as keys/values", "a without a norm", "the memory as queries", "the embeddings"], answer: 0, explanation: "Normalised input, raw memory." },
    { question: "Which sub-layer is causal?", options: ["Self-attention", "Cross-attention", "FFN", "All three"], answer: 0, explanation: "Over the target." },
    { question: "The decoder layer's output shape is…", options: ["[n_t × d_model]", "[n_s × d_model]", "[n_t × n_s]", "[n_t × V]"], answer: 0, explanation: "The target stream." },
  ]),
};

// ── 8. Encoder-decoder ───────────────────────────────────────────────────────

const SHORT = encoderDecoderForward(ids(["the", "cat", "sat"]), [true, true, true], ids(["<bos>", "a", "cat", "sat", "on", "the"]), MODEL);
const ENCODER_DECODER: Content = {
  id: "encoder-decoder",
  objectives: ["Assemble the full encoder-decoder pass.", "Encode the source once and reuse it in every decoder layer.", "Explain teacher forcing as a forward pass over a shifted target."],
  concept: [
    "The encoder runs once over the source. Then the target — <bos> followed by the reference shifted right during training — runs through every decoder layer, each with causal self-attention and cross-attention to the same encoder output. A final norm and the head give [n_t × V] logits.",
    "Teacher forcing is simply this: during training the decoder sees the true previous tokens, not its own guesses, so every position is trained in one pass. At inference there is no reference; the model generates one token at a time, which Module 08 implements.",
  ],
  connection: "The Learn lesson's “Encoder-decoder models” and “Training objectives” sections; the lab's encoder-decoder explorer runs this exact function on any source and target.",
  formula: { caption: "Encoder-decoder", expression: "memory = Encoder(source)\ny⁰ = embed(target)      yˡ = DecLayer_l(yˡ⁻¹, memory)\nlogits = LN(y^L) · Eᵀ", where: [{ symbol: "target", meaning: "<bos> + reference shifted right (training)" }] },
  shapes: [
    ["source / target", "[n_s] / [n_t]", "independent lengths"],
    ["memory", "[n_s × d]", "computed once"],
    ["logits", "[n_t × V]", "one distribution per target position"],
  ],
  diagram: { caption: "Encode once, decode with cross-attention in every layer.", highlight: ["encoder", "decoder-layer", "encoder-decoder"] },
  worked: [
    { label: "source → memory", working: SRC_WORDS.join(" "), result: shape(ENC_DEC.encoder.output) },
    { label: "target", working: "<bos> + reference shifted right", result: TGT_WORDS.join(" ") },
    { label: "logits", working: "", result: shape(ENC_DEC.logits) },
    { label: "top 3 after “a₁”", working: "synthetic weights", result: top(ENC_DEC.logits[1] ?? []) },
    { label: "source of 3, target of 6", working: "cross weights per layer", result: `${shape(SHORT.layers[0]?.cross.heads[0]?.weights ?? [])}, logits ${shape(SHORT.logits)}` },
    { label: "empty target", working: "", result: errorText(() => encoderDecoderForward(SRC, REAL, [], MODEL)) },
  ],
  trace: {
    snippet: "encoder-decoder-forward",
    caption: "encoderDecoderForward(source, real, target)",
    steps: [
      { line: "const encoder = encoderForward(sourceIds, sourceReal, model);", title: "Encode once", note: "Seven source rows of memory.", tensors: [tt("memory", ENC_DEC.encoder.output, SRC_LABELS, D8)] },
      { line: "const selfMask = decoderMask(targetIds.map(() => true));", title: "Target mask", note: "Causal.", tensors: [tt("self mask", bits(ENC_DEC.masks.self), TGT_LABELS, TGT_LABELS, {}, 0)] },
      { line: "const cross = crossMask(targetIds.length, sourceReal);", title: "Cross mask", note: "[4 × 7]: padding only.", tensors: [tt("cross mask", bits(ENC_DEC.masks.cross), TGT_LABELS, SRC_LABELS, { highlightColumn: 6 }, 0)] },
      { line: "const layer = decoderLayer(stream, encoder.output, params, model.arrangement, { self: selfMask, cross });", title: "Decoder layers", note: "Every layer reads the same memory.", tensors: [tt("layer 2 output", ENC_DEC.layers[1]?.output ?? [], TGT_LABELS, D8)] },
      { line: "return { encoder, input, layers, output, logits: vocabularyProjection(output, model), masks: { self: selfMask, cross } };", title: "Head", note: "One distribution per target position.", tensors: [tt("logits", ENC_DEC.logits, TGT_LABELS, VOCAB, {}, 2)] },
    ],
  },
  interpretation: "Changing any source word changes every target position's logits; changing a target word changes only that position and later ones.",
  code: [{ snippet: "encoder-decoder-forward", caption: "encoderDecoderForward (lib/architectures/architectures.ts)" }],
  walkthrough: [
    { snippet: "encoder-decoder-forward", line: "const encoder = encoderForward(sourceIds, sourceReal, model);", explanation: "Reuses the encoder-only pass; its output is the memory." },
    { snippet: "encoder-decoder-forward", line: "const cross = crossMask(targetIds.length, sourceReal);", explanation: "Built from the SOURCE flags: target × source." },
    { snippet: "encoder-decoder-forward", line: "const input = embedTokens(targetIds, model.embeddings);", explanation: "Source and target share one embedding table here (as in T5)." },
    { snippet: "encoder-decoder-forward", line: "for (const params of model.decoder) {", explanation: "Decoder layers with cross-attention, not the decoder-only blocks." },
    { snippet: "encoder-decoder-forward", line: "stream = layer.output;", explanation: "The target stream flows; the memory stays fixed." },
  ],
  sharedCode: [],
  concepts: [
    { name: "Composition of tested functions", why: "The full model is ten lines calling functions that each have their own tests." },
    { name: "Returning nested results", why: "`encoder`, `layers` and `masks` are kept so tests can check every dependency." },
    { name: "Immutability", why: "The memory is computed once and read by every layer; nothing modifies it." },
  ],
  complexity: { time: "Encoder O(L_e · (n_s² · d + n_s · d · d_ff)) + decoder O(L_d · (n_t² · d + n_t · n_s · d + n_t · d · d_ff)) + head O(n_t · d · V).", auxiliary: "O(L · (n_s + n_t) · d + L · h · (n_s² + n_t² + n_t · n_s)) for intermediates.", total: "Plus O(n_t · V) for the logits.", note: "Encoding is paid once per source, however many target tokens are generated." },
  mistakes: [
    { mistake: "Using raw source embeddings as memory", consequence: "The encoder is skipped." },
    { mistake: "Ignoring source padding in the cross mask", consequence: "The decoder reads <pad>." },
    { mistake: "Feeding the unshifted reference", consequence: "Position i sees the token it should predict." },
  ],
  related: related("encoder-decoder", "enc-dec", "Encoder-decoder"),
  quiz: arrange([
    { question: "How many times does the encoder run per source?", options: ["Once", "Once per decoder layer", "Once per target token", "Twice"], answer: 0, explanation: "Memory is reused." },
    { question: "Teacher forcing feeds the decoder…", options: ["the true previous tokens", "its own guesses", "the source", "random tokens"], answer: 0, explanation: "Shifted reference." },
    { question: "Source of 3, target of 6: logits are…", options: ["[6 × V]", "[3 × V]", "[9 × V]", "[6 × 3]"], answer: 0, explanation: "Per target position." },
    { question: "Which part sees the whole source?", options: ["Cross-attention in every decoder layer", "Only the first decoder layer", "Only the head", "Nothing"], answer: 0, explanation: "No causal part over the source." },
  ]),
};

// ── 9. Vocabulary head ───────────────────────────────────────────────────────

const E_T = (EMBEDDINGS.table[0] ?? []).map((_, j) => EMBEDDINGS.table.map((r) => r[j] ?? 0));
const LAST = DEC.output[DEC.output.length - 1] ?? [];
const LAST_LOGITS = DEC.logits[DEC.logits.length - 1] ?? [];
const VOCABULARY_HEAD: Content = {
  id: "vocabulary-head",
  objectives: ["Project hidden states to vocabulary logits with a tied or untied head.", "Turn logits into probabilities and a greedy prediction.", "Name each family's training output: MLM, next-token, conditional generation."],
  concept: [
    "The head maps each hidden state [d] to V logits. Tied heads reuse the embedding table: logit_v = h · E[v], the dot product with word v's embedding (GPT-2, T5). Untied heads use a separate [d × V] matrix (LLaMA). Softmax turns logits into probabilities; argmax gives a greedy guess.",
    "What the outputs are trained to predict differs by family: an encoder (BERT) predicts masked tokens at their positions (MLM); a decoder-only model predicts the next token at every position; an encoder-decoder model predicts the next target token given the source (conditional generation).",
  ],
  connection: "The Learn lesson's “Training objectives” section compares MLM, next-token prediction and conditional generation; the lab's decoder explorer shows the probabilities this head produces.",
  formula: { caption: "The vocabulary head", expression: "logits = h · Eᵀ (+ b)      p = softmax(logits)      ŷ = argmax p", where: [{ symbol: "Eᵀ", meaning: "[d_model × V], tied to the embeddings" }, { symbol: "b", meaning: "optional bias, one per word" }] },
  shapes: [
    ["h", "[n × d_model]", "final hidden states"],
    ["Eᵀ or W", `[d_model × ${SUMMARY.vocabSize}]`, "tied or untied"],
    ["logits", "[n × V]", "one score per word"],
  ],
  diagram: { caption: "The head turns states into word scores.", highlight: ["head"] },
  worked: [
    { label: "last hidden state", working: "after “sat”", result: row(LAST) },
    { label: "logit for “cat”", working: "h · E[cat]", result: num((EMBEDDINGS.table[4] ?? []).reduce((s, e, j) => s + e * (LAST[j] ?? 0), 0)) },
    { label: "all 12 logits", working: "h · Eᵀ", result: row(LAST_LOGITS) },
    { label: "top 3 probabilities", working: "softmax", result: top(LAST_LOGITS) },
    { label: "greedy prediction", working: "argmax", result: VOCAB[LAST_LOGITS.indexOf(Math.max(...LAST_LOGITS))] ?? "?" },
    { label: "h with 4 values", working: "", result: errorText(() => vocabularyProjection([[1, 2, 3, 4]], MODEL)) },
  ],
  trace: {
    snippet: "vocabulary-projection",
    caption: "vocabularyProjection(decoder output, MODEL)",
    steps: [
      { line: "export function vocabularyProjection(", title: "Hidden states in", note: "Four positions, d_model wide.", tensors: [tt("h", DEC.output, TGT_LABELS, D8, { highlightRow: 3 })] },
      { line: "const weights = model.outputWeights ??", title: "Tied: build Eᵀ", note: "No outputWeights, so the table is transposed to [8 × 12].", tensors: [tt("Eᵀ", E_T, D8, VOCAB, {}, 2)] },
      { line: "return linearProjection(hidden, weights, bias);", title: "h · Eᵀ", note: "Each row: 12 scores.", tensors: [tt("logits", DEC.logits, TGT_LABELS, VOCAB, { highlightRow: 3 }, 2)] },
    ],
  },
  interpretation: "A tied head scores a word by how well the state lines up with that word's own embedding; with synthetic weights the winner is arbitrary.",
  code: [{ snippet: "vocabulary-projection", caption: "vocabularyProjection (lib/architectures/architectures.ts)" }],
  walkthrough: [
    { snippet: "vocabulary-projection", line: 'model: Pick<ArchitectureModel, "embeddings" | "outputWeights">', explanation: "`Pick` asks only for the two fields it reads, so tests can pass a minimal object." },
    { snippet: "vocabulary-projection", line: "const weights = model.outputWeights ??", explanation: "Untied head if given; otherwise build Eᵀ." },
    { snippet: "vocabulary-projection", line: "model.embeddings.table.map((row) => row[j] ?? 0)", explanation: "Column j of E becomes row j of Eᵀ." },
    { snippet: "vocabulary-projection", line: "return linearProjection(hidden, weights, bias);", explanation: "The head is one more linear layer." },
    { snippet: "predict-next-v3", line: "const state = hidden[hidden.length - 1] ?? [];", explanation: "Generation reads only the last position." },
    { snippet: "predict-next-v3", line: "return logits.indexOf(Math.max(...logits));", explanation: "Argmax: the index of the largest logit, not its value." },
  ],
  sharedCode: [],
  concepts: [
    { name: "Pick<T, K>", why: "A function that needs two fields should not demand a whole model." },
    { name: "Nullish coalescing", why: "`a ?? b` uses b only when a is undefined: the tied fallback." },
    { name: "Spread into Math.max", why: "`Math.max(...logits)` then `indexOf` is a readable argmax for V = 12." },
  ],
  complexity: { time: "O(n · d · V) for the logits (+ O(d · V) to build Eᵀ).", auxiliary: "O(d · V) for Eᵀ when tied.", total: "O(n · V) returned.", note: "For GPT-2, V · d ≈ 38.6M multiplications per position: often the largest single matrix." },
  mistakes: [
    { mistake: "Reading the first position for the next token", consequence: "Every prefix predicts the same thing." },
    { mistake: "Returning the max logit instead of its index", consequence: "A score, not a token id." },
    { mistake: "Using h · E instead of h · Eᵀ", consequence: "A shape error (or nonsense when d = V)." },
  ],
  related: related("training-objectives", "decoder", "Decoder-only stack"),
  quiz: arrange([
    { question: "A tied head computes…", options: ["h · Eᵀ", "h · E", "E · h", "softmax(E)"], answer: 0, explanation: "Dot product with each word's embedding." },
    { question: "Greedy prediction is…", options: ["the argmax of the logits", "the max logit value", "a random sample", "the mean"], answer: 0, explanation: "Softmax is monotonic, so argmax of logits = argmax of probabilities." },
    { question: "BERT's pre-training output predicts…", options: ["masked tokens", "the next token", "the source sentence", "the sentence length"], answer: 0, explanation: "MLM." },
    { question: "An untied head for d = 768, V = 50,257 adds how many parameters?", options: ["≈ 38.6M", "≈ 0.8M", "≈ 7.1M", "none"], answer: 0, explanation: "768 · 50,257." },
  ]),
};

// ── 10. Testing and complexity ───────────────────────────────────────────────

const GPT2_COUNT = architectureParameterCount("decoder-only", GPT2);
const BLOCK_768 = blockParameterCount({ dModel: 768, heads: 12, dFf: 3072, ffn: "standard", norm: "layer" }).total;
const TINY_COUNT = architectureParameterCount("encoder-decoder", TINY);
const TESTING: Content = {
  id: "testing",
  objectives: ["Write the tests that define each family: causal isolation, padding invariance, shapes.", "Count parameters per family and reproduce GPT-2 small.", "State time and memory with what is and is not counted."],
  concept: [
    "Architecture tests check dependencies, not values: (1) in a decoder, changing token k leaves outputs before k identical within 1e-12; (2) in an encoder, it changes earlier outputs; (3) changing a padded token changes nothing; (4) cross-attention weights are [n_t × n_s] for unequal lengths. These hold for any weights, so synthetic weights test them fully.",
    "Parameter counts add up embeddings, blocks, cross-attention (encoder-decoder only), final norms and an untied head. With tied embeddings and 1,024 learned positions added, the formula gives GPT-2 small's published 124,439,808 — a strong check that every term is right.",
  ],
  connection: "The Learn lesson's “Comparing models” section uses these counts; the lab's family explorer shows each family's shapes side by side.",
  formula: { caption: "Counting a model", expression: "total = V·d + L_e·block + L_d·(block + cross) + norms (+ V·d if untied)", where: [{ symbol: "block", meaning: "4d² + 4d + 2·d·d_ff + d_ff + d + 4d (LayerNorm, biases)" }, { symbol: "cross", meaning: "4d² + 4d + 2d, encoder-decoder only" }] },
  shapes: [["config", "numbers", "d_model, heads, d_ff, V, layers, tied"]],
  diagram: { caption: "Counts summarise the whole architecture.", highlight: ["cost"] },
  worked: [
    { label: "GPT-2 block", working: "blockParameterCount(768, 12, 3072)", result: fmt(BLOCK_768) },
    { label: "GPT-2 decoder", working: "12 blocks + final LayerNorm", result: fmt(GPT2_COUNT.decoder) },
    { label: "GPT-2 embeddings", working: "50,257 × 768 (tied head)", result: fmt(GPT2_COUNT.embeddings) },
    { label: "+ 1,024 × 768 positions", working: "learned positions", result: fmt(GPT2_COUNT.total + 1024 * 768) },
    { label: "lesson model, encoder-decoder", working: "d 8, d_ff 16, V 12, 2 + 2 layers", result: fmt(TINY_COUNT.total) },
    { label: "3 heads, d_model 8", working: "", result: errorText(() => architectureParameterCount("decoder-only", { ...TINY, heads: 3 })) },
  ],
  trace: {
    snippet: "architecture-parameter-count",
    caption: "architectureParameterCount(\"encoder-decoder\", lesson sizes)",
    steps: [
      { line: "const block = blockParameterCount(config).total;", title: "One block", note: "Attention 288 + FFN 280 + two norms 32.", tensors: [], values: [{ label: "block", value: fmt(blockParameterCount(TINY).total) }] },
      { line: "const cross = multiHeadParameterCount({ dModel: d, heads: config.heads }, { bias: config.bias !== false }).total + norm; // + its norm", title: "Cross-attention", note: "Another attention and its norm.", tensors: [], values: [{ label: "cross", value: "304" }] },
      { line: "const embeddings = config.vocabSize * d;", title: "Embeddings", note: "12 × 8.", tensors: [], values: [{ label: "embeddings", value: fmt(TINY_COUNT.embeddings) }] },
      { line: "const decoder = kind === \"encoder-only\" ? 0 : config.decoderLayers * (block + (kind === \"encoder-decoder\" ? cross : 0)) + norm;", title: "Decoder", note: "2 · (600 + 304) + 16.", tensors: [], values: [{ label: "encoder", value: fmt(TINY_COUNT.encoder) }, { label: "decoder", value: fmt(TINY_COUNT.decoder) }] },
      { line: "const total = embeddings + encoder + decoder + head;", title: "Total", note: "Tied, so the head adds nothing.", tensors: [], values: [{ label: "total", value: fmt(TINY_COUNT.total) }] },
    ],
  },
  interpretation: "Encoder-decoder models pay for cross-attention in every decoder layer; at equal layer counts they are larger than the decoder-only model with the same blocks.",
  code: [{ snippet: "architecture-parameter-count", caption: "architectureParameterCount (lib/architectures/cost.ts)" }],
  walkthrough: [
    { snippet: "architecture-parameter-count", line: "if (!Number.isSafeInteger(config.vocabSize) || config.vocabSize < 1)", explanation: "Validate before multiplying." },
    { snippet: "architecture-parameter-count", line: 'const norm = config.norm === "layer" ? 2 * d : d;', explanation: "LayerNorm has γ and β; RMSNorm only γ." },
    { snippet: "architecture-parameter-count", line: "const head = config.tiedEmbeddings ? 0 : config.vocabSize * d;", explanation: "Tying saves V · d parameters." },
    { snippet: "architecture-parameter-count", line: 'const encoder = kind === "decoder-only" ? 0 : config.encoderLayers * block + norm;', explanation: "Each stack ends with its own final norm." },
    { snippet: "architecture-parameter-count", line: "if (!Number.isSafeInteger(total))", explanation: "Refuse counts beyond 2⁵³ instead of rounding silently." },
  ],
  sharedCode: [],
  concepts: [
    { name: "Property-based thinking", why: "Causal isolation and padding invariance hold for any weights, so they test structure, not numbers." },
    { name: "Tolerances", why: "Comparisons use 1e-12: equal in exact arithmetic, but summed in different orders." },
    { name: "Safe integers", why: "Counts of real models exceed 10⁸; `Number.isSafeInteger` guards exactness." },
  ],
  complexity: { time: "Counting is O(1).", auxiliary: "O(1).", total: "O(1).", note: "Forward-pass time: O(L · (n² · d + n · d · d_ff) + n · d · V); memory for activations O(L · n · d) plus O(L · h · n²) if attention weights are kept." },
  mistakes: [
    { mistake: "Comparing floats with ===", consequence: "Spurious failures from summation order." },
    { mistake: "Counting cross-attention in decoder-only models", consequence: "An inflated count; GPT-2 would not match 124,439,808." },
    { mistake: "Counting an untied head when weights are tied", consequence: "≈ 38.6M extra for GPT-2." },
  ],
  related: related("model-comparison", "families", "Architecture families"),
  quiz: arrange([
    { question: "Which test proves a decoder is causal?", options: ["Change token k; outputs before k are unchanged", "Logits sum to 1", "Weights are positive", "The output has n rows"], answer: 0, explanation: "Causal isolation." },
    { question: "GPT-2 small's published count is…", options: ["124,439,808", "117,000,000", "7,087,872", "38,597,376"], answer: 0, explanation: "With learned positions." },
    { question: "Which family pays for cross-attention?", options: ["Encoder-decoder", "Decoder-only", "Encoder-only", "All"], answer: 0, explanation: "Only it has an encoder output to read." },
    { question: "Why can synthetic weights test these properties?", options: ["They hold for any weights", "They are trained", "They are zero", "They are random each run"], answer: 0, explanation: "Structure, not values." },
  ]),
};

export const TA_LESSON_CONTENT: readonly Content[] = [CONFIGURATION, ENCODER_MASKS, CAUSAL_MASKS, CROSS_ATTENTION, ENCODER_STACK, DECODER_ONLY, DECODER_LAYER_LESSON, ENCODER_DECODER, VOCABULARY_HEAD, TESTING];
