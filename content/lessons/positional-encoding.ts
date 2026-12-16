import { EXAMPLE_EMBEDDINGS, EXAMPLE_POSITIONS, EXAMPLE_VOCABULARY } from "../embeddings/example-data";
import {
  ORDER_EMBEDDINGS,
  ORDER_TOKENS,
  ROPE_2D,
  ROPE_4D,
  ROPE_POSITION_PAIRS,
  SMALL_D,
  type OrderToken,
} from "../positional-encoding/example-data";
import { addPositions } from "../../lib/embeddings/positional";
import { add, angleDegrees, dot, formatNumber, formatVector, norm } from "../../lib/embeddings/vector-math";
import { permuteRows, simpleSelfAttention } from "../../lib/positional/order";
import {
  applyRoPE,
  calculateAttentionScore,
  ropeAngles,
  ropeAttentionScore,
  ropeFrequencies,
} from "../../lib/positional/rope";
import {
  angularFrequency,
  createPositionalEncodingMatrix,
  createSinusoidalEncoding,
  shiftEncoding,
  wavelength,
} from "../../lib/positional/sinusoidal";
import type { Lesson } from "./types";

/**
 * Learn content for Module 03: Positional Encoding.
 *
 * Every number is computed when this module loads: sinusoidal values and RoPE rotations by
 * lib/positional, the toy attention by lib/positional/order.ts, and token vectors come from the
 * hand-made example data in content/positional-encoding/example-data.ts and content/embeddings.
 * Example token vectors, queries and keys are educational, not trained parameters; sinusoidal
 * values are exact outputs of the published formula. Captions say which is which.
 *
 * Sources: Vaswani et al. (2017) “Attention Is All You Need”, §3.4–3.5 and Table 3;
 * Su et al. (2021) “RoFormer: Enhanced Transformer with Rotary Position Embedding”;
 * Chen et al. (2023) “Extending Context Window of Large Language Models via Positional
 * Interpolation”; Press et al. (2021) “Train Short, Test Long” (ALiBi); Llama Team (2024)
 * “The Llama 3 Herd of Models”, §3.2; Hugging Face Transformers documentation and source for
 * BERT, GPT-2, GPT-J, LLaMA and T5.
 */

const n = (value: number, digits = 2) => formatNumber(value, digits);
const v = (vector: readonly number[], digits = 2) => formatVector(vector, digits);
const deg = (radians: number) => formatNumber((radians * 180) / Math.PI, 1);
/** Angle between two vectors, in radians. */
const angleBetween = (a: readonly number[], b: readonly number[]) => (angleDegrees(a, b) * Math.PI) / 180;
const count = (value: number) => value.toLocaleString("en-US");

// §02: the same toy attention on two word orders, without and with positions.
const rowsFor = (tokens: readonly OrderToken[]) => tokens.map((token) => ORDER_EMBEDDINGS[token]);
const ORDER_A: readonly OrderToken[] = ORDER_TOKENS; // dog bites man
const SWAP = [2, 1, 0]; // man bites dog = positions reversed
const ORDER_B = permuteRows(ORDER_A, SWAP);
const plainA = simpleSelfAttention(rowsFor(ORDER_A)).outputs;
const plainB = simpleSelfAttention(rowsFor(ORDER_B)).outputs;
const smallPE = createPositionalEncodingMatrix(3, SMALL_D);
const posA = simpleSelfAttention(addPositions(rowsFor(ORDER_A), smallPE)).outputs;
const posB = simpleSelfAttention(addPositions(rowsFor(ORDER_B), smallPE)).outputs;
const outputOf = (outputs: readonly (readonly number[])[], order: readonly OrderToken[], token: OrderToken) =>
  outputs[order.indexOf(token)] ?? [];

// §05: PE(2) for d = 4, and a 6 × 8 table.
const PE2 = createSinusoidalEncoding(2, SMALL_D);
const TABLE_8 = createPositionalEncodingMatrix(6, 8);

// §06: frequencies for d = 8 and d = 512; the shift property.
const FREQ_D = 8;
const shifted = shiftEncoding(createSinusoidalEncoding(3, FREQ_D), 4);
const target = createSinusoidalEncoding(7, FREQ_D);
const shiftError = Math.max(...shifted.map((x, i) => Math.abs(x - (target[i] ?? 0))));

// §07: heatmap (40 positions × 32 dimensions), waves (d = 16), and dot products between positions.
const HEAT_POSITIONS = 40;
const HEAT_D = 32;
const HEATMAP = createPositionalEncodingMatrix(HEAT_POSITIONS, HEAT_D);
const WAVE_D = 16;
const WAVE_X = Array.from({ length: 41 }, (_, i) => i);
const WAVE_DIMS = [0, 2, 4, 6];
const WAVES = createPositionalEncodingMatrix(WAVE_X.length, WAVE_D);
const OFFSETS = [0, 1, 2, 4, 8, 16];
const peDot = (p: number, k: number) => dot(createSinusoidalEncoding(p, WAVE_D), createSinusoidalEncoding(p + k, WAVE_D));

// §08: learned table lookup, reusing the Embeddings lesson's example table.
const catRow = EXAMPLE_EMBEDDINGS[EXAMPLE_VOCABULARY.indexOf("cat")] ?? [];
const catAt1 = add(catRow, EXAMPLE_POSITIONS[1] ?? []);
const catAt3 = add(catRow, EXAMPLE_POSITIONS[3] ?? []);

// §10: the 2D rotation picture (d = 2 → θ₀ = 1 rad per position) and angles for d = 8.
const q2 = ROPE_2D.query;
const k2 = ROPE_2D.key;
const q2r = applyRoPE(q2, ROPE_2D.queryPosition);
const k2r = applyRoPE(k2, ROPE_2D.keyPosition);
const ANGLE_POSITION = 3;
const angles8 = ropeAngles(ANGLE_POSITION, 8);
const thetas8 = ropeFrequencies(8);

// §11: scores for several (m, n) pairs, d = 4.
const plainScore = calculateAttentionScore(ROPE_4D.query, ROPE_4D.key);
const pairScore = ([m, k]: readonly [number, number]) => ropeAttentionScore(ROPE_4D.query, ROPE_4D.key, m, k);

const pad2 = (i: number) => `d${i}`;
const EXPERIMENT = "/learn/positional-encoding/experiment";

export const positionalEncodingLesson: Lesson = {
  moduleId: "positional-encoding",
  sections: [
    // ── 01 ────────────────────────────────────────────────────────────────────
    {
      id: "why-position",
      title: "Why Transformers need positional information",
      objective: "Explain why token embeddings alone carry no information about where a token sits in a sequence.",
      blocks: [
        {
          type: "paragraph",
          text: "Module 02 turned each token ID into a vector by looking up a row of the embedding matrix. That row describes which token it is, its identity, and it is the same row wherever the token appears. Nothing in it says whether the token came first, last or somewhere in between.",
        },
        {
          type: "paragraph",
          text: "Word order carries meaning. “dog bites man” and “man bites dog” contain the same three tokens and therefore the same three embedding vectors. Only the order differs, and the order decides who bit whom. A model that sees the vectors without their order cannot tell these sentences apart.",
        },
        {
          type: "definitions",
          items: [
            { term: "Token identity", definition: "Which token this is: “dog”, ID 3. Captured by the token embedding, a learned row of E." },
            { term: "Token position", definition: "Where the token sits: index 0, 1, 2, … in the sequence. Must be supplied separately." },
            { term: "Positional information", definition: "Any mechanism that makes the model's computation depend on positions: an added vector, a rotation, or a bias in attention." },
          ],
        },
        {
          type: "paragraph",
          text: "Recurrent networks read tokens one at a time, so order is built into how they process a sequence. A Transformer processes all positions in parallel with self-attention, which compares every token with every other token at once. That parallelism is what makes Transformers fast to train, and it is also why order has to be added explicitly.",
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “the embedding already knows the word order”",
          text: "An embedding row depends only on the token ID. “dog” gets the same vector at position 0 and at position 2. Order must come from a separate positional mechanism.",
        },
      ],
    },

    // ── 02 ────────────────────────────────────────────────────────────────────
    {
      id: "without-position",
      title: "What happens without position information",
      objective: "Show with a worked example that self-attention without positions is permutation-equivariant.",
      blocks: [
        {
          type: "paragraph",
          text: "Self-attention (Module 04) produces, for each position, a weighted average of all the token vectors, with weights computed from dot products between them. To see what it does with order, this section uses the simplest possible version: no learned projections, every vector acting as its own query, key and value.",
        },
        {
          type: "formula",
          caption: "A minimal self-attention step (simplified: no learned weight matrices)",
          expression: "output = softmax(X·Xᵀ / √d) · X",
          where: [
            { symbol: "X", meaning: "the input matrix: one row per token, in sequence order" },
            { symbol: "X·Xᵀ", meaning: "every pair of tokens' dot product: how strongly each token matches each other token" },
            { symbol: "√d", meaning: "square root of the vector dimension d, which keeps scores in a moderate range" },
            { symbol: "softmax", meaning: "applied to each row, turning scores into weights that are positive and sum to 1" },
          ],
        },
        {
          type: "table",
          caption: `Outputs for each token with no positional information (d = ${SMALL_D}, hand-made example vectors)`,
          columns: ["Token", "Output in “dog bites man”", "Output in “man bites dog”"],
          rows: ORDER_TOKENS.map((token) => [token, v(outputOf(plainA, ORDER_A, token), 3), v(outputOf(plainB, ORDER_B, token), 3)]),
        },
        {
          type: "paragraph",
          text: "Each token's output is identical in both sentences; the rows have only moved to different positions. This is permutation equivariance: reorder the input rows and the output rows are reordered in exactly the same way, with no other change. Every weight depends only on which two vectors are compared, never on where they sit. Real attention first multiplies X by learned matrices to form queries, keys and values, but those act on each row separately, so the conclusion does not change.",
        },
        {
          type: "table",
          caption: "The same computation after adding sinusoidal position vectors (§05) to each input row",
          columns: ["Token", "Output in “dog bites man”", "Output in “man bites dog”"],
          rows: ORDER_TOKENS.map((token) => [token, v(outputOf(posA, ORDER_A, token), 3), v(outputOf(posB, ORDER_B, token), 3)]),
        },
        {
          type: "paragraph",
          text: "Once each row carries a vector for its position, “dog” at position 0 and “dog” at position 2 are different inputs, so they produce different outputs. The two sentences are now distinguishable.",
        },
        {
          type: "callout",
          tone: "note",
          title: "Causal masks",
          text: "Decoder-only models apply a causal mask so that each position attends only to itself and earlier positions (Module 04). Different positions then see different sets of tokens, which already breaks the symmetry shown here. This section considers attention without a mask, where the effect is exact.",
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “attention reads the sentence left to right”",
          text: "Attention compares all positions at once. Without positional information or a mask, nothing in the computation distinguishes the first token from the last.",
        },
        {
          type: "check",
          questions: [
            {
              question: "Without positional information, what happens to the attention outputs if the input tokens are reordered?",
              options: [
                "They are reordered in the same way, with no other change.",
                "They all become zero.",
                "They change unpredictably.",
                "They stay in the original order.",
              ],
              answer: 0,
              explanation: "Attention is permutation-equivariant: each output depends only on the vectors, so moving the inputs moves the outputs.",
            },
          ],
        },
        {
          type: "related",
          items: [
            { label: "Sequence order: reorder tokens and compare", href: `${EXPERIMENT}#order`, kind: "experiment" },
          ],
        },
      ],
    },

    // ── 03 ────────────────────────────────────────────────────────────────────
    {
      id: "where-position-enters",
      title: "Where positional information enters the architecture",
      objective: "Place positional information in the Transformer pipeline, and tell input-level methods from attention-level ones.",
      blocks: [
        {
          type: "flow",
          caption: "Absolute methods: position vectors are added to the token embeddings once, before the first block",
          steps: [
            { label: "Text", kind: "data", detail: "dog bites man" },
            { label: "Tokenizer", kind: "process" },
            { label: "Token IDs", kind: "data", detail: "one per token" },
            { label: "Embedding lookup", kind: "process" },
            { label: "Token embeddings", kind: "data", detail: "identity" },
            { label: "Add position vectors", kind: "process" },
            { label: "Input vectors X", kind: "data", detail: "identity + position" },
            { label: "Transformer blocks", kind: "process" },
          ],
        },
        {
          type: "formula",
          caption: "Input-level positional information",
          expression: "xᵢ = E[tᵢ] + P[i]",
          where: [
            { symbol: "xᵢ", meaning: "the input vector at position i, which the first Transformer block receives" },
            { symbol: "E[tᵢ]", meaning: "the token embedding: row tᵢ of the embedding matrix, where tᵢ is the token ID at position i" },
            { symbol: "P[i]", meaning: "the position vector for position i, either looked up from a learned table (§08) or computed by a formula (§05)" },
          ],
        },
        {
          type: "paragraph",
          text: "The original Transformer also multiplied the embeddings by √d_model before adding the position vectors (Vaswani et al., 2017, §3.4). After the addition, a single vector carries both identity and position, and every later layer works with that mixture.",
        },
        {
          type: "paragraph",
          text: "Rotary Position Embedding (RoPE, §09) works elsewhere. The input vectors stay as plain token embeddings; inside every attention layer, the queries and keys are rotated by an angle that depends on their position. Other methods, such as the relative biases of T5 and ALiBi, add a position-dependent number directly to the attention scores.",
        },
        {
          type: "table",
          caption: "Where each family of methods acts",
          columns: ["Method", "Acts on", "When"],
          rows: [
            ["Learned absolute embeddings", "Input vectors: xᵢ = E[tᵢ] + P[i]", "Once, before the first block"],
            ["Sinusoidal encoding", "Input vectors: xᵢ = E[tᵢ] + PE(i)", "Once, before the first block"],
            ["RoPE", "Queries and keys inside attention", "In every attention layer"],
            ["Relative biases (T5, ALiBi)", "Attention scores", "In every attention layer"],
          ],
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “every Transformer adds a position vector to its embeddings”",
          text: "Only absolute methods do. RoPE leaves the embeddings untouched and acts inside attention; relative-bias methods change the attention scores. Which mechanism a model uses is a design choice documented for each model.",
        },
      ],
    },

    // ── 04 ────────────────────────────────────────────────────────────────────
    {
      id: "absolute-versus-relative",
      title: "Absolute versus relative position",
      objective: "Distinguish encoding where a token is from encoding how far apart two tokens are.",
      blocks: [
        {
          type: "paragraph",
          text: "There are two kinds of question a model may need to answer about order. Absolute: “is this token at position 7?” Relative: “is this token two positions before that one?” Many language patterns are relative. An adjective usually sits just before its noun wherever the phrase appears in the text.",
        },
        {
          type: "definitions",
          items: [
            { term: "Absolute position", definition: "Each position index 0, 1, 2, … gets its own representation. The model must learn how positions relate." },
            { term: "Relative position", definition: "The computation depends on the offset n − m between two tokens, so the same pattern applies anywhere in the sequence." },
            { term: "Shift invariance", definition: "Moving both tokens by the same amount leaves a relative quantity unchanged: (m, n) and (m + s, n + s) have the same offset." },
          ],
        },
        {
          type: "paragraph",
          text: "Learned and sinusoidal encodings are absolute: P[i] depends on i alone. Sinusoids were chosen partly because relative offsets are easy to express in them (§06), but the model still has to learn to use that. RoPE rotates each query and key by its own absolute position, yet the attention score between them depends only on their offset (§11). Su et al. (2021) describe RoPE as encoding absolute position while incorporating explicit relative position dependency in self-attention.",
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “relative methods ignore absolute position entirely”",
          text: "RoPE still rotates each vector by its absolute position; only the score between a query and a key reduces to the offset. Other parts of a model, such as a causal mask, can also carry absolute information.",
        },
      ],
    },

    // ── 05 ────────────────────────────────────────────────────────────────────
    {
      id: "sinusoidal",
      title: "Sinusoidal positional encoding",
      objective: "Compute a sinusoidal positional encoding by hand and explain every symbol in the formula.",
      blocks: [
        {
          type: "paragraph",
          text: "The original Transformer (Vaswani et al., 2017, §3.5) computes each position's vector from sine and cosine functions instead of learning it. Dimensions come in pairs: dimension 2i holds a sine and dimension 2i + 1 the cosine of the same angle.",
        },
        {
          type: "formula",
          caption: "Sinusoidal positional encoding (Vaswani et al., 2017)",
          expression: "PE(pos, 2i)     = sin(pos / 10000^(2i / d_model))\nPE(pos, 2i + 1) = cos(pos / 10000^(2i / d_model))",
          where: [
            { symbol: "pos", meaning: "the position index: 0 for the first token, 1 for the second, …" },
            { symbol: "i", meaning: "the pair index, from 0 to d_model/2 − 1; dimensions 2i and 2i + 1 form pair i" },
            { symbol: "d_model", meaning: "the model dimension: the length of every token embedding and of every position vector" },
            { symbol: "10000", meaning: "a fixed base chosen by the authors; it sets how slowly the lowest frequency turns" },
            { symbol: "PE(pos, j)", meaning: "component j of the position vector for position pos; every value lies between −1 and 1" },
          ],
        },
        {
          type: "table",
          caption: `Worked example: PE(2) with d_model = ${SMALL_D} (exact values from the formula)`,
          columns: ["Dimension", "Pair i", "Function", "Angle 2 / 10000^(2i/4)", "Value"],
          rows: PE2.map((value, dim) => {
            const pair = Math.floor(dim / 2);
            return [String(dim), String(pair), dim % 2 === 0 ? "sin" : "cos", n(2 * angularFrequency(pair, SMALL_D), 4), n(value, 4)];
          }),
        },
        {
          type: "paragraph",
          text: `So PE(2) = \`${v(PE2, 4)}\`. Pair 0 turns by 1 radian per position, pair 1 by only 10000^(−1/2) = 0.01 radian per position. Why use a sine and a cosine of the same angle? Together they pin down the angle without ambiguity, since sin alone gives the same value for two different angles in each turn, and the pair (sin, cos) is a point on a circle that can be rotated. That rotation is what makes offsets easy to express (§06).`,
        },
        {
          type: "matrix",
          caption: "The first six positions with d_model = 8",
          rowLabels: TABLE_8.map((_, pos) => `pos ${pos}`),
          columnLabels: Array.from({ length: 8 }, (_, i) => pad2(i)),
          values: TABLE_8,
          note: "Computed from the formula, not example data: every model using this encoding with d_model = 8 would have exactly these values. Row 0 is always [0, 1, 0, 1, …] because sin 0 = 0 and cos 0 = 1.",
        },
        {
          type: "paragraph",
          text: "Because the vectors come from a formula, the encoding has no parameters and can be computed for any position. Vaswani et al. note that it “may allow the model to extrapolate to sequence lengths longer than the ones encountered during training”, which they state as a hypothesis, not a result.",
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “sinusoidal encodings are learned during training”",
          text: "They are fixed. The formula produces the same table before, during and after training; only the model's other weights learn how to use it.",
        },
        {
          type: "related",
          items: [
            { label: "Sinusoidal matrix: the working behind any value", href: `${EXPERIMENT}#sinusoidal`, kind: "experiment" },
          ],
        },
      ],
    },

    // ── 06 ────────────────────────────────────────────────────────────────────
    {
      id: "frequencies",
      title: "Understanding frequencies and wavelengths",
      objective: "Relate each dimension pair to its frequency and wavelength, and explain why the encoding uses many frequencies.",
      blocks: [
        {
          type: "formula",
          caption: "Angular frequency and wavelength of pair i",
          expression: "ωᵢ = 1 / 10000^(2i / d_model)        λᵢ = 2π / ωᵢ = 2π · 10000^(2i / d_model)",
          where: [
            { symbol: "ωᵢ", meaning: "angular frequency: how many radians pair i turns per position" },
            { symbol: "λᵢ", meaning: "wavelength: how many positions pair i needs to complete one full cycle (2π radians)" },
            { symbol: "2π", meaning: "one full turn, about 6.283 radians" },
          ],
        },
        {
          type: "table",
          caption: `Frequencies and wavelengths for d_model = ${FREQ_D}`,
          columns: ["Pair i", "Dimensions", "ωᵢ (rad per position)", "λᵢ (positions per cycle)"],
          rows: Array.from({ length: FREQ_D / 2 }, (_, pair) => [
            String(pair),
            `${2 * pair}, ${2 * pair + 1}`,
            n(angularFrequency(pair, FREQ_D), 4),
            n(wavelength(pair, FREQ_D), 1),
          ]),
        },
        {
          type: "paragraph",
          text: `The wavelengths grow geometrically, by the same factor from one pair to the next; Vaswani et al. describe them as a geometric progression from 2π to 10000 · 2π. With d_model = 512, the shortest is ${n(wavelength(0, 512), 2)} positions and the longest ${count(Math.round(wavelength(255, 512)))}.`,
        },
        {
          type: "paragraph",
          text: "Why many frequencies? A single fast sine repeats every 6.3 positions, so positions 0 and 44 would look almost alike. A single slow sine barely changes between neighbours, so positions 7 and 8 would be hard to separate. Using both makes each position distinct: fast pairs tell neighbours apart, slow pairs tell distant regions apart. It is like the hands of a clock, where the second hand distinguishes nearby moments and the hour hand distinguishes times far apart.",
        },
        {
          type: "formula",
          caption: "Moving k positions is a fixed rotation of each (sin, cos) pair",
          expression: "sin(ω(pos + k)) =  sin(ω·pos)·cos(ωk) + cos(ω·pos)·sin(ωk)\ncos(ω(pos + k)) =  cos(ω·pos)·cos(ωk) − sin(ω·pos)·sin(ωk)",
          where: [
            { symbol: "ω", meaning: "the frequency of one pair" },
            { symbol: "k", meaning: "a fixed offset in positions" },
            { symbol: "cos(ωk), sin(ωk)", meaning: "numbers that depend on k but not on pos, so the same linear map shifts every position by k" },
          ],
        },
        {
          type: "paragraph",
          text: `This is the property Vaswani et al. give for their choice: “for any fixed offset k, PE(pos+k) can be represented as a linear function of PE(pos)”. Checked numerically: rotating every pair of PE(3) by 4·ωᵢ reproduces PE(7) for d_model = 8, with a largest difference of ${shiftError.toExponential(1)}, which is floating-point rounding.`,
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “each dimension stands for a position”",
          text: "No dimension is “position 5”. Every dimension holds a wave across all positions, and a position is identified by the combination of all the waves' values.",
        },
        {
          type: "check",
          questions: [
            {
              question: "With d_model = 8, which pair has the longest wavelength?",
              options: ["Pair 0 (dimensions 0 and 1)", "Pair 1", "Pair 2", "Pair 3 (dimensions 6 and 7)"],
              answer: 3,
              explanation: "λᵢ = 2π · 10000^(2i/8) grows with i, so the last pair turns slowest: about 6,283 positions per cycle.",
            },
            {
              question: "Why does each pair use both a sine and a cosine of the same angle?",
              options: [
                "To make the vector twice as long for no particular reason.",
                "Together they identify the angle uniquely, and a shift by k becomes a fixed rotation of the pair.",
                "Because cosine values are learned and sine values are fixed.",
                "So that every value is positive.",
              ],
              answer: 1,
              explanation: "(sin a, cos a) is a point on a circle. Adding k positions rotates it by ωk, a linear map that does not depend on pos.",
            },
          ],
        },
        {
          type: "related",
          items: [
            { label: "Frequencies: wavelength of every dimension", href: `${EXPERIMENT}#frequencies`, kind: "experiment" },
          ],
        },
      ],
    },

    // ── 07 ────────────────────────────────────────────────────────────────────
    {
      id: "visualizing",
      title: "Visualizing positional encoding values",
      objective: "Read a positional-encoding heatmap and wave plot, and connect their patterns to the frequencies.",
      blocks: [
        {
          type: "heatmap",
          caption: `Sinusoidal encoding for positions 0–${HEAT_POSITIONS - 1} with d_model = ${HEAT_D}`,
          rowAxis: "Position",
          columnAxis: "Dimension",
          rowLabels: HEATMAP.map((_, pos) => String(pos)),
          columnLabels: Array.from({ length: HEAT_D }, (_, i) => String(i)),
          values: HEATMAP,
          range: [-1, 1],
          note: "Exact values of the formula. Left columns change colour quickly from row to row (high frequency); right columns barely change over 40 positions (low frequency), and their odd dimensions stay near cos 0 = 1.",
        },
        {
          type: "series",
          caption: `Four sine dimensions across positions 0–40 (d_model = ${WAVE_D})`,
          xLabel: "Position",
          yLabel: "Value",
          x: WAVE_X,
          series: WAVE_DIMS.map((dim) => ({
            label: `dim ${dim} (λ ≈ ${n(wavelength(dim / 2, WAVE_D), 1)})`,
            values: WAVES.map((row) => row[dim] ?? 0),
          })),
          yRange: [-1, 1],
          note: "Positions are whole numbers, so each wave exists only at the dots; lines join them to make the shape visible. Dimension 0 completes a cycle every 6.3 positions, dimension 6 only about once every 199.",
        },
        {
          type: "paragraph",
          text: "Dot products between position vectors reveal the relative structure. For each pair, sin(a)·sin(b) + cos(a)·cos(b) = cos(a − b), so PE(p) · PE(q) = Σᵢ cos(ωᵢ(p − q)): it depends only on the offset p − q.",
        },
        {
          type: "table",
          caption: `PE(p) · PE(p + k) for d_model = ${WAVE_D}, starting at two different positions`,
          columns: ["Offset k", "p = 0", "p = 10"],
          rows: OFFSETS.map((k) => [String(k), n(peDot(0, k), 4), n(peDot(10, k), 4)]),
        },
        {
          type: "paragraph",
          text: `The two columns match: the similarity between two positions depends on how far apart they are, not where they are. The dot product is largest at offset 0, where it equals ${WAVE_D / 2}, one per pair, and is generally lower for larger offsets. It does not fall steadily, though: it is a sum of cosines, so it can rise again, from ${n(peDot(0, 4), 2)} at offset 4 to ${n(peDot(0, 6), 2)} at offset 6.`,
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “the heatmap shows what the model learned”",
          text: "It shows the fixed encoding that is added to the input. What a trained model does with those values depends on its learned weights, which this picture does not show.",
        },
        {
          type: "related",
          items: [
            { label: "Sinusoidal matrix: an interactive heatmap", href: `${EXPERIMENT}#sinusoidal`, kind: "experiment" },
            { label: "Frequencies: waves across positions", href: `${EXPERIMENT}#frequencies`, kind: "experiment" },
          ],
        },
      ],
    },

    // ── 08 ────────────────────────────────────────────────────────────────────
    {
      id: "learned",
      title: "Learned positional embeddings",
      objective: "Describe a learned position table, perform a position lookup, and explain its maximum-length limit.",
      blocks: [
        {
          type: "paragraph",
          text: "The simplest alternative to a formula is to learn the position vectors. A learned position table P works exactly like the embedding matrix from Module 02, except that its rows are indexed by position instead of token ID. Position i reads row P[i], and that row is added to the token embedding.",
        },
        {
          type: "matrix",
          caption: "A small position table P: 5 positions × 4 dimensions",
          rowLabels: EXAMPLE_POSITIONS.map((_, pos) => `pos ${pos}`),
          columnLabels: ["d0", "d1", "d2", "d3"],
          values: EXAMPLE_POSITIONS,
          note: "Educational example: hand-made values, the same table as in the Embeddings lesson. A real table starts random and is learned; it has one row per supported position and d_model columns.",
        },
        {
          type: "table",
          caption: "Position lookup: the same token “cat” at two positions (educational example values)",
          columns: ["Position", "E[cat]", "P[position]", "x = E[cat] + P[position]"],
          rows: [
            ["1", v(catRow), v(EXAMPLE_POSITIONS[1] ?? []), v(catAt1)],
            ["3", v(catRow), v(EXAMPLE_POSITIONS[3] ?? []), v(catAt3)],
          ],
        },
        {
          type: "paragraph",
          text: "During training, every row of P is a parameter. The rows used by a batch receive gradients and are updated, just like embedding rows. Nothing forces them into waves; they take whatever values help the model predict well.",
        },
        {
          type: "paragraph",
          text: "BERT and GPT-2 both use learned absolute position embeddings: in the Hugging Face implementations the table is an `nn.Embedding` with `max_position_embeddings` rows, and its looked-up rows are added to the token embeddings. The default configurations have 512 positions for BERT and 1,024 for GPT-2.",
        },
        {
          type: "paragraph",
          text: "The table has a fixed number of rows, so it limits sequence length. A model with 512 rows has no vector for position 512, and positions near the end of the table may have been seen rarely in training. Extending such a model means adding rows and training them.",
        },
        {
          type: "table",
          caption: "Learned table versus sinusoidal formula",
          columns: ["", "Learned positional embeddings", "Sinusoidal encoding"],
          rows: [
            ["Values", "Parameters, updated by training", "Fixed by a formula"],
            ["Parameters", "max positions × d_model", "None"],
            ["Beyond the table", "No row exists", "Computable for any position"],
            ["Structure", "Whatever training finds", "Waves at geometrically spaced frequencies"],
          ],
        },
        {
          type: "paragraph",
          text: "In the original paper the choice made little difference on their translation benchmark: replacing sinusoids with learned position embeddings gave “nearly identical results” (Vaswani et al., 2017, Table 3, row E: 25.7 BLEU against 25.8 for the base model).",
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “learned position vectors are just noisy sinusoids”",
          text: "Nothing requires a learned table to look like waves. Its values are whatever the training data and objective produce, and they differ between models.",
        },
        {
          type: "check",
          questions: [
            {
              question: "A model has a learned position table with 1,024 rows. What happens for a token at position 1,024?",
              options: [
                "The table computes a new row from a formula.",
                "There is no row for it; the model cannot represent that position without being extended and trained.",
                "It reuses row 0.",
                "Learned tables have no length limit.",
              ],
              answer: 1,
              explanation: "Positions 0 to 1,023 have rows. A learned table has no rule for producing rows it was never given.",
            },
          ],
        },
        {
          type: "related",
          items: [
            { label: "Learned table: lookup and its length limit", href: `${EXPERIMENT}#learned`, kind: "experiment" },
          ],
        },
      ],
    },

    // ── 09 ────────────────────────────────────────────────────────────────────
    {
      id: "rope",
      title: "Rotary Position Embedding (RoPE)",
      objective: "Explain what RoPE rotates, where in the model it acts, and why it was introduced.",
      blocks: [
        {
          type: "paragraph",
          text: "Rotary Position Embedding was introduced by Su et al. (2021) in RoFormer. Its goal was to make the attention score between two tokens depend on their relative position, while keeping the simplicity of encoding each token's own position. It does this with rotations instead of additions.",
        },
        {
          type: "flow",
          caption: "RoPE inside one attention layer (the token embeddings themselves are not changed)",
          steps: [
            { label: "Input vectors X", kind: "data", detail: "no position added" },
            { label: "Project with W_Q and W_K", kind: "process" },
            { label: "Queries q, keys k", kind: "data" },
            { label: "Rotate pair i by position × θᵢ", kind: "process" },
            { label: "Rotated q′, k′", kind: "data" },
            { label: "Dot products q′ · k′", kind: "process" },
            { label: "Attention scores", kind: "data", detail: "depend on n − m" },
          ],
        },
        {
          type: "list",
          items: [
            "Only queries and keys are rotated. Values, which carry the content that attention mixes, are not.",
            "The rotation happens in every attention layer, on that layer's queries and keys, not once at the input.",
            "A rotation never changes a vector's length, only its direction, so RoPE adds no extra magnitude to the representation.",
            "Some models rotate only part of each head's dimensions. In GPT-J, for example, the `rotary_dim` setting (64 by default in Hugging Face's configuration) sets how many dimensions are rotated.",
          ],
        },
        {
          type: "paragraph",
          text: "RoPE is used by many recent decoder-only language models. Hugging Face's LLaMA documentation, for instance, states that LLaMA “replaces absolute positional embeddings with rotary positional embeddings (RoPE)”. It is not universal: BERT and GPT-2 use learned tables, T5 uses relative biases, and the original Transformer uses sinusoids.",
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “RoPE is a vector added to the token embedding”",
          text: "RoPE adds nothing. It multiplies each query and key by a rotation matrix inside attention, so the input embeddings stay purely about token identity.",
        },
      ],
    },

    // ── 10 ────────────────────────────────────────────────────────────────────
    {
      id: "rope-rotation",
      title: "RoPE rotation mathematics",
      objective: "Rotate a pair of coordinates by a position-dependent angle, and compute the angles for every pair.",
      blocks: [
        {
          type: "formula",
          caption: "Rotating one pair (x, y) by angle φ",
          expression: "[x′, y′] = [x·cos φ − y·sin φ,  x·sin φ + y·cos φ]\n\n[x′]   [cos φ  −sin φ] [x]\n[y′] = [sin φ   cos φ] [y]",
          where: [
            { symbol: "(x, y)", meaning: "two coordinates of a query or key that form one pair" },
            { symbol: "φ", meaning: "the rotation angle in radians; positive turns anticlockwise" },
            { symbol: "(x′, y′)", meaning: "the rotated pair; its length √(x′² + y′²) equals √(x² + y²)" },
          ],
        },
        {
          type: "formula",
          caption: "The angle for pair i at position m (Su et al., 2021)",
          expression: "φ = m · θᵢ      θᵢ = 10000^(−2i / d),   i = 0, 1, …, d/2 − 1",
          where: [
            { symbol: "m", meaning: "the position of the token whose query or key is being rotated" },
            { symbol: "θᵢ", meaning: "the frequency of pair i, in radians per position; the same schedule as the sinusoidal encoding's ωᵢ" },
            { symbol: "d", meaning: "the dimension being rotated (a head's dimension), which must be even so it splits into pairs" },
          ],
        },
        {
          type: "vectors",
          caption: `A 2D query and key before and after rotation (d = 2, so θ₀ = 1 radian per position)`,
          axisLabels: ["x", "y"],
          points: [
            { label: "q", x: q2[0], y: q2[1] },
            { label: "k", x: k2[0], y: k2[1] },
            { label: `q′ (m = ${ROPE_2D.queryPosition})`, x: q2r[0] ?? 0, y: q2r[1] ?? 0 },
            { label: `k′ (n = ${ROPE_2D.keyPosition})`, x: k2r[0] ?? 0, y: k2r[1] ?? 0 },
          ],
          fromOrigin: true,
          angle: [`q′ (m = ${ROPE_2D.queryPosition})`, `k′ (n = ${ROPE_2D.keyPosition})`],
          note: `Educational example values. The query turns by ${ROPE_2D.queryPosition} rad (${deg(ROPE_2D.queryPosition)}°) and the key by ${ROPE_2D.keyPosition} rad (${deg(ROPE_2D.keyPosition)}°). The marked angle is the angle between q′ and k′, not a frequency θᵢ: it is the original ${deg(angleBetween(q2, k2))}° between q and k plus the offset n − m = ${ROPE_2D.keyPosition - ROPE_2D.queryPosition} rad (${deg(ROPE_2D.keyPosition - ROPE_2D.queryPosition)}°), which is why only the offset matters (§11). Their lengths are unchanged: |q| = |q′| = ${n(norm(q2), 3)} and |k| = |k′| = ${n(norm(k2), 3)}. With d = 2 there is one pair, so this picture is the whole vector; real heads have dozens of pairs, each turning at its own speed.`,
        },
        {
          type: "table",
          caption: `Rotation angles at position m = ${ANGLE_POSITION} for d = 8`,
          columns: ["Pair i", "θᵢ (rad per position)", "Angle m·θᵢ (rad)", "Angle (degrees)"],
          rows: thetas8.map((theta, i) => [String(i), n(theta, 4), n(angles8[i] ?? 0, 4), deg(angles8[i] ?? 0)]),
        },
        {
          type: "paragraph",
          text: `Pair 0 turns a full radian per position, so it wraps around the circle every ${n(wavelength(0, 8), 1)} positions. The last pair turns ${n(thetas8[3] ?? 0, 3)} radian per position, a full turn only every ${count(Math.round(wavelength(3, 8)))} positions. As with sinusoids, fast pairs resolve small offsets and slow pairs large ones.`,
        },
        {
          type: "callout",
          tone: "note",
          title: "Which coordinates form a pair",
          text: "The RoFormer paper pairs neighbouring coordinates: (x₀, x₁), (x₂, x₃), … (interleaved). Many implementations instead pair coordinate i with coordinate i + d/2, the first half with the second, often through a helper called `rotate_half`. The two layouts are the same mathematics with the coordinates stored in a different order: reorder the vector and the scores agree. A model's weights must be used with the layout they were trained in. This course uses the interleaved layout.",
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “a 2D picture shows how RoPE moves a real query”",
          text: "A real head has many pairs, each rotated by a different angle. A 2D picture shows one pair, a single slice of the vector, not the whole rotated vector.",
        },
        {
          type: "related",
          items: [
            { label: "RoPE: rotate your own query and key", href: `${EXPERIMENT}#rope`, kind: "experiment" },
          ],
        },
      ],
    },

    // ── 11 ────────────────────────────────────────────────────────────────────
    {
      id: "rope-attention",
      title: "How RoPE affects attention scores",
      objective: "Show why the RoPE attention score depends only on the offset n − m, and test it with a worked example.",
      blocks: [
        {
          type: "formula",
          caption: "Why the score depends only on the offset",
          expression: "q′ · k′ = (R(mθ) q) · (R(nθ) k)\n        = q · R(mθ)ᵀ R(nθ) k\n        = q · R((n − m)θ) k",
          where: [
            { symbol: "R(φ)", meaning: "the rotation matrix for angle φ, applied pair by pair with each pair's own θᵢ" },
            { symbol: "m, n", meaning: "the positions of the query and the key" },
            { symbol: "R(mθ)ᵀ R(nθ)", meaning: "undoing a turn by mθ, then turning by nθ, is the same as turning by (n − m)θ" },
          ],
        },
        {
          type: "paragraph",
          text: "Each vector is rotated by its own absolute position, but in the dot product only the difference between the two rotations survives. The score therefore depends on the query, the key and their offset n − m, and not on where the pair sits in the sequence.",
        },
        {
          type: "table",
          caption: `Scores q′ · k′ for q = ${v(ROPE_4D.query, 1)}, k = ${v(ROPE_4D.key, 1)} (d = 4, θ = [1, 0.01]; educational example values)`,
          columns: ["Query position m", "Key position n", "Offset n − m", "Score q′ · k′"],
          rows: ROPE_POSITION_PAIRS.map((pair) => [String(pair[0]), String(pair[1]), n(pair[1] - pair[0], 0), n(pairScore(pair), 4)]),
        },
        {
          type: "paragraph",
          text: `The first four rows share the offset 1 and give the same score, from positions (0, 1) to (500, 501): moving both tokens together changes nothing. Offset 0 gives the unrotated score q · k = ${n(plainScore, 4)}. Offsets 3 and −3 give different scores, so the direction of the offset matters too.`,
        },
        {
          type: "paragraph",
          text: "Su et al. (2021) also show that with this frequency schedule the attention score tends to decay as the relative distance grows, which they present as a useful bias for language, since nearby tokens often matter more. It is a tendency of the formulation, not a hard rule: a model can still learn to attend far away.",
        },
        {
          type: "paragraph",
          text: "RoPE does not by itself make a model work on sequences longer than those seen in training. Larger offsets produce rotation angles the model never saw. Several methods address this: Position Interpolation (Chen et al., 2023) scales position indices down to fit the trained range and then fine-tunes briefly; others change the base. Llama 3, for example, raised the RoPE base frequency to 500,000 (Llama Team, 2024, §3.2).",
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “RoPE lets a model handle any sequence length”",
          text: "The rotation is defined for any position, but a model is only reliable on the offsets it was trained with. Extending context usually needs adjustments such as interpolation and further training.",
        },
        {
          type: "check",
          questions: [
            {
              question: "With RoPE, a query at position 4 and a key at position 6 have score s. What is the score for the same vectors at positions 104 and 106?",
              options: ["Also s", "s + 100", "Always 0", "It cannot be predicted"],
              answer: 0,
              explanation: "Both pairs have offset n − m = 2. The score is q · R(2θ) k in both cases.",
            },
            {
              question: "Which vectors does RoPE rotate?",
              options: ["The token embeddings", "Queries and keys", "Values", "The attention weights"],
              answer: 1,
              explanation: "Only queries and keys, inside each attention layer. Values are not rotated.",
            },
          ],
        },
        {
          type: "related",
          items: [
            { label: "RoPE: shift both positions and compare scores", href: `${EXPERIMENT}#rope`, kind: "experiment" },
          ],
        },
      ],
    },

    // ── 12 ────────────────────────────────────────────────────────────────────
    {
      id: "comparison",
      title: "Comparing positional encoding methods",
      objective: "Compare learned, sinusoidal and rotary methods on what they represent, where they act and how they handle length.",
      blocks: [
        {
          type: "table",
          caption: "Three methods side by side",
          columns: ["", "Learned absolute", "Sinusoidal", "RoPE"],
          rows: [
            ["How position is represented", "A learned vector per position", "Sines and cosines of the position", "A rotation angle per pair"],
            ["Where it is applied", "Added to the input embeddings", "Added to the input embeddings", "Queries and keys, in every attention layer"],
            ["Learned?", "Yes: max positions × d parameters", "No: fixed formula", "No: fixed angles (base and dimensions are design choices)"],
            ["Sequence length", "Limited to the table's rows", "Defined for any position; generalisation not guaranteed", "Defined for any position; long offsets need care"],
            ["Relative position", "Must be learned", "Offsets are linear maps; the model must learn to use them", "Score depends only on n − m"],
            ["Main limitation", "Fixed maximum length", "Position mixed into the content vector once, at the input", "Extrapolation beyond trained lengths"],
          ],
        },
        {
          type: "table",
          caption: "Representative models (as documented by their papers or Hugging Face implementations)",
          columns: ["Model", "Position mechanism", "Detail"],
          rows: [
            ["Transformer (Vaswani et al., 2017)", "Sinusoidal, added at the input", "Embeddings scaled by √d_model first"],
            ["BERT", "Learned absolute, added at the input", "Default configuration: 512 positions"],
            ["GPT-2", "Learned absolute, added at the input", "Default configuration: 1,024 positions"],
            ["RoFormer (Su et al., 2021)", "RoPE", "The paper that introduced it"],
            ["GPT-J", "RoPE on part of each head", "`rotary_dim` = 64 in the default configuration"],
            ["LLaMA", "RoPE", "Replaced absolute positional embeddings"],
            ["Llama 3", "RoPE", "Base frequency raised to 500,000"],
            ["T5", "Relative bias added to attention scores", "Distances grouped into 32 buckets by default"],
          ],
        },
        {
          type: "paragraph",
          text: "Other designs exist. ALiBi (Press et al., 2021) adds no position vectors at all; it subtracts a penalty proportional to the distance from each attention score, and was proposed to let models trained on short sequences work on longer ones.",
        },
        {
          type: "list",
          items: [
            "Vaswani et al. (2017), “Attention Is All You Need”, §3.4–3.5 and Table 3.",
            "Su et al. (2021), “RoFormer: Enhanced Transformer with Rotary Position Embedding”.",
            "Chen et al. (2023), “Extending Context Window of Large Language Models via Positional Interpolation”.",
            "Press, Smith and Lewis (2021), “Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation”.",
            "Llama Team (2024), “The Llama 3 Herd of Models”, §3.2.",
            "Hugging Face Transformers documentation and source code for BERT, GPT-2, GPT-J, LLaMA and T5.",
          ],
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “one method is best for every model”",
          text: "Each trades off parameters, length behaviour and how relative position is expressed. Model designers choose; this table describes documented choices, not a ranking.",
        },
        {
          type: "related",
          items: [
            { label: "Compare methods: the same tokens under each method", href: `${EXPERIMENT}#compare`, kind: "experiment" },
          ],
        },
      ],
    },

    // ── 13 ────────────────────────────────────────────────────────────────────
    {
      id: "misconceptions",
      title: "Common misconceptions",
      objective: "Recognise and correct the most common misunderstandings about positional information.",
      blocks: [
        {
          type: "table",
          caption: "Claims and what is actually true",
          columns: ["Claim", "What is true"],
          rows: [
            ["Token embeddings encode position.", "They encode identity only; the same token has the same row everywhere."],
            ["All Transformers use sinusoidal encoding.", "Many use learned tables, RoPE, relative biases or other schemes."],
            ["Sinusoidal encodings are trained.", "They are fixed by a formula; only the rest of the model is trained."],
            ["RoPE adds a vector to the embeddings.", "RoPE rotates queries and keys inside attention and adds nothing."],
            ["RoPE rotates the values too.", "Only queries and keys are rotated."],
            ["A heatmap or 2D plot shows the full representation.", "It shows a slice or a fixed input table, not what a trained model computes."],
            ["Positional methods make any length work.", "Models are reliable on lengths and offsets they were trained on."],
          ],
        },
        {
          type: "paragraph",
          text: "Two further subtleties. First, adding a position vector mixes position and content into one vector; nothing keeps them in separate dimensions, and the model has to learn to disentangle them. Second, the toy attention in §02 has no learned weights. It shows what attention cannot do without position information, not how a trained model behaves.",
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “position information is only needed for long texts”",
          text: "Even three tokens need it: “dog bites man” and “man bites dog” are indistinguishable to unmasked attention without it.",
        },
      ],
    },

    // ── 14 ────────────────────────────────────────────────────────────────────
    {
      id: "pipeline-summary",
      title: "Complete pipeline summary",
      objective: "Trace text all the way to position-aware attention scores, for both input-level methods and RoPE.",
      blocks: [
        {
          type: "flow",
          caption: "With learned or sinusoidal positions",
          steps: [
            { label: "Text", kind: "data" },
            { label: "Tokenizer", kind: "process" },
            { label: "Token IDs", kind: "data" },
            { label: "Embedding lookup", kind: "process" },
            { label: "Token embeddings", kind: "data" },
            { label: "Add P[i] or PE(i)", kind: "process" },
            { label: "Input vectors X", kind: "data" },
            { label: "Attention in each block", kind: "process" },
          ],
        },
        {
          type: "flow",
          caption: "With RoPE",
          steps: [
            { label: "Text", kind: "data" },
            { label: "Tokenizer", kind: "process" },
            { label: "Token IDs", kind: "data" },
            { label: "Embedding lookup", kind: "process" },
            { label: "Token embeddings = X", kind: "data" },
            { label: "Project to q, k; rotate by position", kind: "process" },
            { label: "Position-aware scores", kind: "data" },
          ],
        },
        {
          type: "paragraph",
          text: "Module 04, Self-Attention, picks up from here: how queries, keys and values are formed, how scores become weights, and how a causal mask restricts which positions a token may attend to.",
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “positional information is a single step that happens once”",
          text: "For input-level methods it is added once; with RoPE it is applied again in every attention layer.",
        },
        {
          type: "check",
          questions: [
            {
              question: "In a model with learned absolute positions, where does position information enter?",
              options: [
                "It is added to the token embeddings before the first block.",
                "It rotates queries and keys in each layer.",
                "It is part of the token ID.",
                "It is added to the output probabilities.",
              ],
              answer: 0,
              explanation: "xᵢ = E[tᵢ] + P[i], once, at the input.",
            },
            {
              question: "Which statement about sinusoidal encoding is correct?",
              options: [
                "Its values are updated by gradient descent.",
                "Each dimension pair is a wave with its own frequency, and the values are fixed by a formula.",
                "It works only for sequences up to 512 tokens.",
                "It is applied to the values in attention.",
              ],
              answer: 1,
              explanation: "PE(pos, 2i) and PE(pos, 2i + 1) are the sine and cosine of pos · ωᵢ, with no learned parameters.",
            },
          ],
        },
      ],
    },
  ],
  summary: [
    "Token embeddings encode identity, not position; without positional information, unmasked self-attention is permutation-equivariant and cannot tell “dog bites man” from “man bites dog”.",
    "Absolute methods add a position vector to each token embedding before the first block: either learned rows of a table (BERT, GPT-2) or fixed sinusoids (the original Transformer).",
    "Sinusoidal encoding pairs a sine and a cosine at geometrically spaced frequencies; shifting by k positions is a fixed rotation of each pair.",
    "Learned tables have one row per supported position, so their length is limited to the table.",
    "RoPE rotates each pair of query and key coordinates by position × θᵢ inside attention; the score then depends only on the offset n − m.",
    "Different models use different mechanisms; long-context behaviour depends on training, not only on the formula.",
  ],
};
