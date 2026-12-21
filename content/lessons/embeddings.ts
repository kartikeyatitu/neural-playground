import {
  add,
  angleDegrees,
  cosine,
  distance,
  dot,
  formatNumber as num,
  formatVector as vec,
  lookupRows,
  norm,
  oneHot,
  scale,
  subtract,
  vectorTimesMatrix,
} from "../../lib/embeddings/vector-math";
import {
  ANALOGY_POINTS,
  COSINE_A,
  COSINE_B,
  EXAMPLE_DIMENSIONS,
  EXAMPLE_EMBEDDINGS,
  EXAMPLE_POSITIONS,
  EXAMPLE_RANDOM_ROWS,
  EXAMPLE_TOKENS,
  EXAMPLE_VOCABULARY,
  TRAINING_STEP,
} from "../embeddings/example-data";
import { trainingStep } from "../../lib/embeddings/training";
import type { Lesson } from "./types";

/**
 * Learn content for Module 02: Embeddings.
 *
 * Every number in this lesson comes from the small, hand-made example data in
 * content/embeddings/example-data.ts (shared with the Experiment) and is
 * computed with lib/embeddings/vector-math.ts, so prose and arithmetic always agree.
 * The data is educational: real embedding tables are learned, and have tens of thousands
 * of rows and hundreds or thousands of columns. Captions say so wherever numbers appear.
 */

export {
  ANALOGY_POINTS,
  COSINE_A,
  COSINE_B,
  EXAMPLE_DIMENSIONS,
  EXAMPLE_EMBEDDINGS,
  EXAMPLE_POSITIONS,
  EXAMPLE_RANDOM_ROWS,
  EXAMPLE_TOKENS,
  EXAMPLE_VOCABULARY,
  TRAINING_STEP,
};

const E = EXAMPLE_EMBEDDINGS;
const V = EXAMPLE_VOCABULARY.length;
const D = EXAMPLE_DIMENSIONS.length;
const row = (token: (typeof EXAMPLE_VOCABULARY)[number]) => E[EXAMPLE_VOCABULARY.indexOf(token)] ?? [];

const count = (value: number) => value.toLocaleString("en-US");

// Section 2: one-hot vectors are all equally far apart.
const oneHotCatDog = distance(oneHot(2, V), oneHot(3, V));
const oneHotCatAnd = distance(oneHot(2, V), oneHot(6, V));

// Section 4: table sizes.
const LARGE_V = 50_000;
const LARGE_D = 768;
const largeParameters = LARGE_V * LARGE_D;
const largeMegabytes = (largeParameters * 4) / 1_000_000;

// Section 5: lookup equals one-hot × E.
const catByMultiplication = vectorTimesMatrix(oneHot(2, V), E);
const sentenceIds = EXAMPLE_TOKENS.map((token) => token.id);
const sentenceRows = lookupRows(E, sentenceIds);

// Section 6: random rows.
const randomCosine = cosine(EXAMPLE_RANDOM_ROWS.cat, EXAMPLE_RANDOM_ROWS.dog);

// Section 7: one gradient step with softmax cross-entropy ("sat" is the correct next token).
const step = (() => {
  const { embedding, outputs, learningRate } = TRAINING_STEP;
  const result = trainingStep({ embedding, outputs: [outputs.sat, outputs.ran], target: 0 }, learningRate);
  return {
    logits: result.before.logits,
    pSat: result.before.probabilities[0] ?? 0,
    pRan: result.before.probabilities[1] ?? 0,
    loss: result.before.loss,
    gradient: result.gradient,
    updated: result.updated,
    newPSat: result.after.probabilities[0] ?? 0,
    newLoss: result.after.loss,
  };
})();

// Section 8: geometry in the 2D analogy picture.
const point = (label: string) => {
  const found = ANALOGY_POINTS.find((p) => p.label === label);
  return found ? [found.x, found.y] : [0, 0];
};
const manToWoman = subtract(point("woman"), point("man"));
const kingToQueen = subtract(point("queen"), point("king"));
const analogyResult = add(subtract(point("king"), point("man")), point("woman"));

const neighbours = (["dog", "ran", "sat", "the", "and"] as const).map((token) => ({
  token,
  distance: distance(row("cat"), row(token)),
  cosine: cosine(row("cat"), row(token)),
}));

// Section 9: dot product versus cosine similarity.
const B2 = scale(COSINE_B, 2);
const negA = scale(COSINE_A, -1);
const cosAB = cosine(COSINE_A, COSINE_B);

// Section 10: token embedding + position vector.
const inputRows = sentenceRows.map((embedding, position) => add(embedding, EXAMPLE_POSITIONS[position] ?? []));
const theAt0 = inputRows[0] ?? [];
const theAt3 = inputRows[3] ?? [];

const EDUCATIONAL_TABLE_NOTE =
  "Educational example: the values are hand-picked so the arithmetic is easy to follow. A real table is learned during training and has far more rows and columns.";

export const embeddingsLesson: Lesson = {
  moduleId: "embeddings",
  sections: [
    // 01
    {
      id: "why-embeddings",
      title: "Why embeddings are necessary",
      objective: "Explain why a model cannot compute directly with token IDs and what an embedding layer provides instead.",
      blocks: [
        {
          type: "paragraph",
          text: "The tokenizer from Module 01 turns text into a sequence of token IDs: integers such as 1, 2 and 6. A neural network, however, is built from additions and multiplications of real numbers, organised as vectors and matrices. It needs every token as a list of numbers it can multiply, compare and adjust.",
        },
        {
          type: "paragraph",
          text: "An embedding layer provides exactly that. It stores one vector for every token in the vocabulary and, for each token ID in the input, hands the model the matching vector. Those vectors start random and are adjusted during training, so they end up holding whatever information about each token helped the model make better predictions.",
        },
        {
          type: "flow",
          caption: "Where embeddings sit",
          steps: [
            { label: "Text", kind: "data", detail: "the cat and the dog" },
            { label: "Tokenizer", kind: "process" },
            { label: "Token IDs", kind: "data", detail: "1, 2, 6, 1, 3" },
            { label: "Embedding layer", kind: "process" },
            { label: "Vectors", kind: "data", detail: "5 vectors of 4 numbers" },
            { label: "Rest of the model", kind: "process" },
          ],
          note: "Toy sizes used throughout this lesson: a 7-token vocabulary and 4 numbers per vector.",
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “the model reads the token IDs”",
          text: "The model never computes with the ID itself. The ID is only used to pick a vector; everything after that point works on the vector.",
        },
      ],
    },

    // 02
    {
      id: "ids-versus-vectors",
      title: "Token IDs versus numerical vectors",
      objective: "Distinguish categorical token IDs from vectors, and explain why one-hot vectors are not enough.",
      blocks: [
        {
          type: "tokens",
          caption: "The running example, with IDs from a made-up 7-token vocabulary",
          source: "the cat and the dog",
          pieces: EXAMPLE_TOKENS.map((token, index) => ({ text: index === 0 ? token.text : ` ${token.text}`, id: token.id })),
          note: "Illustrative IDs. Both occurrences of “the” get the same ID, 1.",
        },
        {
          type: "paragraph",
          text: "Token IDs are categorical: they name a category, like a ticket number, and their size and order mean nothing. “dog” has ID 3 and “cat” has ID 2, but dog is not “one more” than cat. The average of “the” (1) and “sat” (4) is 2.5, which is not a token at all. If the vocabulary were renumbered, a trained model would work exactly as well once its table rows were reordered to match.",
        },
        {
          type: "paragraph",
          text: "A first attempt at turning IDs into vectors is the one-hot vector: as long as the vocabulary, all zeros except a 1 at the token's ID. It removes the false ordering, but every pair of different tokens is now equally unrelated.",
        },
        {
          type: "table",
          caption: "Three ways to represent “cat” (ID 2) in a 7-token vocabulary",
          columns: ["Representation", "Value for “cat”", "Length", "What it can express"],
          rows: [
            ["Token ID", "`2`", "1 number", "Which token it is; the number itself means nothing"],
            ["One-hot vector", `\`${vec(oneHot(2, V), 0)}\``, `${V} numbers (= vocabulary size)`, "Which token it is, with no false ordering; all tokens equally far apart"],
            ["Embedding vector", `\`${vec(row("cat"))}\``, `${D} numbers (chosen size d)`, "Learned features; related tokens can be close"],
          ],
        },
        {
          type: "paragraph",
          text: `With one-hot vectors, the distance from “cat” to “dog” is √2 ≈ ${num(oneHotCatDog)}, and from “cat” to “and” it is also ${num(oneHotCatAnd)}. Their dot product is always 0. Nothing about one token can carry over to a related token, and with a vocabulary of 50,000 tokens each vector would have 50,000 entries. Embeddings fix both problems: they are short and dense, and their values are learned.`,
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “similar IDs mean similar tokens”",
          text: "Neighbouring IDs are unrelated by design. Tokenizers assign IDs by construction order (for BPE, roughly the order merges were learned), not by meaning.",
        },
        {
          type: "check",
          questions: [
            {
              question: "Tokens with IDs 41 and 42 are…",
              options: ["probably similar in meaning", "no more related than any other two tokens", "next to each other in every sentence", "one embedding row apart, so their vectors are close"],
              answer: 1,
              explanation: "IDs are arbitrary labels. Which tokens end up with similar vectors is learned in training, not implied by their IDs.",
            },
          ],
        },
      ],
    },

    // 03
    {
      id: "what-a-vector-represents",
      title: "What an embedding vector represents",
      objective: "Describe an embedding as a learned, distributed representation, without assigning human meanings to single dimensions.",
      blocks: [
        {
          type: "paragraph",
          text: `An embedding vector is a list of d real numbers that the model uses as its starting description of a token. In this lesson d = ${D}; in real models d is typically between a few hundred and several thousand.`,
        },
        {
          type: "paragraph",
          text: "The numbers are learned features. Training pushes tokens that behave similarly in the training text, appearing in similar contexts and predicting similar continuations, towards similar vectors. This is the distributional idea: a token is characterised by the company it keeps.",
        },
        {
          type: "paragraph",
          text: "The representation is distributed: information about a token is spread across many dimensions at once, and each dimension takes part in describing many tokens. Training only rewards useful directions in the space as a whole; it never asks any single axis to mean anything a human would name.",
        },
        {
          type: "callout",
          tone: "note",
          title: "About this lesson's numbers",
          text: "The example table was written by hand so that “cat” and “dog” point in similar directions, and so do “sat” and “ran”. That mimics what training tends to produce, but no model learned these values.",
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “dimension 2 is the animal dimension”",
          text: "Individual dimensions of a learned embedding rarely line up with human concepts. Any rotation of the whole space would work equally well for the model, so the axes themselves have no privileged meaning. Interpretable directions, where they exist, usually cut across many dimensions.",
        },
        {
          type: "related",
          items: [
            { label: "3D vectors", href: "/learn/embeddings/experiment#vectors-3d", kind: "experiment" },
            { label: "Understanding and creating vectors", href: "/learn/embeddings/implement#vectors", kind: "implement" },
          ],
        },
      ],
    },

    // 04
    {
      id: "embedding-matrix",
      title: "The embedding matrix and its dimensions",
      objective: "State the shape of an embedding matrix, compute its parameter count and explain what controls each dimension.",
      blocks: [
        {
          type: "formula",
          caption: "Shape of the embedding matrix",
          expression: "E ∈ ℝ^(V × d)      parameters = V × d",
          where: [
            { symbol: "E", meaning: "the embedding matrix: one row per token" },
            { symbol: "ℝ^(V × d)", meaning: "a grid of real numbers with V rows and d columns" },
            { symbol: "V", meaning: "vocabulary size, fixed by the tokenizer" },
            { symbol: "d", meaning: "embedding dimension, a design choice made when the model is built" },
          ],
        },
        {
          type: "matrix",
          caption: `Example embedding matrix: V = ${V} tokens, d = ${D} dimensions`,
          rowLabels: EXAMPLE_VOCABULARY,
          columnLabels: EXAMPLE_DIMENSIONS,
          values: E,
          note: EDUCATIONAL_TABLE_NOTE,
        },
        {
          type: "table",
          caption: "Parameter counts",
          columns: ["Table", "V (rows)", "d (columns)", "Parameters (V × d)", "Memory at 4 bytes each"],
          rows: [
            ["This lesson's example", String(V), String(D), String(V * D), `${V * D * 4} bytes`],
            [
              "A realistic size (illustrative)",
              count(LARGE_V),
              count(LARGE_D),
              count(largeParameters),
              `${num(largeMegabytes, 1)} MB`,
            ],
          ],
        },
        {
          type: "paragraph",
          text: "The tokenizer decides V: a larger vocabulary gives shorter sequences but more rows to store and train. The model designer decides d: wider vectors can hold more information but cost more memory and computation in every later layer, because d is also the width of the whole model.",
        },
        {
          type: "callout",
          tone: "note",
          title: "Padding row",
          text: "Row 0 here belongs to `<pad>`, the filler token used to make sequences in a batch the same length. Some libraries keep that row at zero and never update it (`padding_idx` in PyTorch). Its vector does not matter because padded positions are masked out later.",
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “the embedding table is a small part of the model”",
          text: `For small and mid-sized models it can be a large share of all parameters: ${count(largeParameters)} numbers in the realistic example above, before a single attention layer.`,
        },
        {
          type: "check",
          questions: [
            {
              question: "A model has V = 32,000 tokens and d = 4,096. How many numbers are in its embedding table?",
              options: ["36,096", "4,096", "131,072,000", "32,000"],
              answer: 2,
              explanation: "One row of d numbers per token: V × d = 32,000 × 4,096 = 131,072,000.",
            },
          ],
        },
        {
          type: "related",
          items: [
            { label: "Matrix size", href: "/learn/embeddings/experiment#matrix-size", kind: "experiment" },
            { label: "The embedding matrix", href: "/learn/embeddings/implement#embedding-matrix", kind: "implement" },
          ],
        },
      ],
    },

    // 05
    {
      id: "embedding-lookup",
      title: "Embedding lookup using token IDs",
      objective: "Perform an embedding lookup by hand and show that it equals multiplying a one-hot vector by the matrix.",
      blocks: [
        {
          type: "paragraph",
          text: "Embedding lookup is row selection: for each token ID in the sequence, copy that row of E. A sequence of T token IDs becomes a matrix with T rows and d columns, one vector per position, in the same order as the tokens.",
        },
        {
          type: "matrix",
          caption: "Looking up “the cat and the dog”",
          rowLabels: EXAMPLE_VOCABULARY,
          columnLabels: EXAMPLE_DIMENSIONS,
          values: E,
          lookup: EXAMPLE_TOKENS,
          note: `${EDUCATIONAL_TABLE_NOTE} Row 1 is selected twice because “the” appears twice: both positions receive an identical vector.`,
        },
        {
          type: "formula",
          caption: "Lookup is the same as a one-hot multiplication",
          expression: "e_t = E[t] = onehot(t) · E",
          where: [
            { symbol: "t", meaning: "a token ID" },
            { symbol: "E[t]", meaning: "row t of the embedding matrix" },
            { symbol: "onehot(t)", meaning: "a 1 × V row vector with a 1 at index t and 0 elsewhere" },
            { symbol: "e_t", meaning: "the embedding vector for token t (length d)" },
          ],
        },
        {
          type: "paragraph",
          text: `Check it for “cat”: \`${vec(oneHot(2, V), 0)}\` · E keeps only row 2, giving \`${vec(catByMultiplication)}\`, the same vector the lookup returned. Libraries implement lookup as indexing because multiplying by a vector that is almost all zeros wastes work, but thinking of it as a matrix product explains how gradients reach the table in section 07.`,
        },
        {
          type: "formula",
          caption: "Shapes for one sequence and for a batch",
          expression: "IDs (T)  →  X (T × d)\nIDs (B × T)  →  X (B × T × d)",
          where: [
            { symbol: "T", meaning: `sequence length in tokens (${sentenceIds.length} in the example)` },
            { symbol: "B", meaning: "batch size: how many sequences are processed together" },
            { symbol: "X", meaning: "the looked-up vectors; each token ID is replaced by its d numbers" },
          ],
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “the lookup computes something about the token”",
          text: "Lookup performs no calculation: the same ID always returns the same stored row, wherever it appears. All context-dependent processing happens in the layers after it.",
        },
        {
          type: "check",
          questions: [
            {
              question: "Embedding lookup for token ID 3 is the same as…",
              options: ["multiplying a one-hot vector with a 1 at position 3 by the embedding matrix", "dividing the matrix by 3", "averaging the first three rows", "a dot product of the ID with each column"],
              answer: 0,
              explanation: "The one-hot vector selects row 3; frameworks skip the multiplication and read the row directly.",
            },
          ],
        },
        {
          type: "related",
          items: [
            { label: "Embedding lookup", href: "/learn/embeddings/experiment#lookup", kind: "experiment" },
            { label: "Embedding lookup", href: "/learn/embeddings/implement#embedding-lookup", kind: "implement" },
          ],
        },
      ],
    },

    // 06
    {
      id: "initialisation",
      title: "How embeddings are initialised and learned",
      objective: "Describe random initialisation and explain that embeddings are learned together with the rest of the model.",
      blocks: [
        {
          type: "formula",
          caption: "A common initialisation",
          expression: "E_ij ~ N(0, σ²)      e.g. σ = 0.02",
          where: [
            { symbol: "E_ij", meaning: "the entry in row i, column j of the embedding matrix" },
            { symbol: "N(0, σ²)", meaning: "a normal distribution with mean 0 and standard deviation σ" },
            { symbol: "σ", meaning: "a small spread chosen by the model designer; 0.02 is one common value" },
          ],
        },
        {
          type: "table",
          caption: "Before training: example rows straight after random initialisation (illustrative values)",
          columns: ["Token", "Vector", "Length ‖v‖"],
          rows: [
            ["cat", `\`${vec(EXAMPLE_RANDOM_ROWS.cat, 3)}\``, num(norm(EXAMPLE_RANDOM_ROWS.cat), 3)],
            ["dog", `\`${vec(EXAMPLE_RANDOM_ROWS.dog, 3)}\``, num(norm(EXAMPLE_RANDOM_ROWS.dog), 3)],
          ],
        },
        {
          type: "paragraph",
          text: `Right after initialisation the rows are small, random and unrelated: the cosine similarity of these two is ${num(randomCosine)}. Nothing yet says that cats and dogs are alike. In high-dimensional spaces, two random vectors are almost always close to perpendicular, with cosine near 0.`,
        },
        {
          type: "list",
          items: [
            "Learned jointly: in a Transformer the embedding matrix is an ordinary parameter, trained by the same loss and optimiser as every other weight. There is no separate embedding-training step.",
            "Pretrained alternatives: older systems often started from separately trained word vectors such as word2vec or GloVe. Modern language models almost always learn their own.",
            "Weight tying: many models reuse the same matrix (transposed) to score the next token at the output, so one table serves both ends of the model.",
          ],
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “embeddings are designed by hand”",
          text: "Nobody writes the values. Only the shape and the initial random spread are chosen; every number is then set by training. This lesson's hand-written table is a teaching device only.",
        },
      ],
    },

    // 07
    {
      id: "training",
      title: "Training through loss and gradient updates",
      objective: "Trace one gradient step from a prediction error back to the embedding row that caused it.",
      blocks: [
        {
          type: "paragraph",
          text: "During training the model predicts the next token, a loss measures how wrong that prediction was, and backpropagation computes how each parameter should change to reduce the loss. For the embedding matrix, only the rows that were looked up in this batch receive a gradient.",
        },
        {
          type: "formula",
          caption: "Gradient-descent update for one embedding row",
          expression: "E[t] ← E[t] − η · ∂L/∂E[t]",
          where: [
            { symbol: "E[t]", meaning: "the row for token t that was used in the forward pass" },
            { symbol: "η", meaning: "learning rate: how large a step to take" },
            { symbol: "L", meaning: "the loss, here cross-entropy: L = −log p(correct next token)" },
            { symbol: "∂L/∂E[t]", meaning: "the gradient: the direction in which the loss grows fastest" },
          ],
        },
        {
          type: "paragraph",
          text: `A worked step, shrunk to 2 dimensions. The model sees “cat” with embedding e = \`${vec(TRAINING_STEP.embedding)}\` and must choose the next token from two candidates. It scores each candidate with a dot product against an output vector, w_sat = \`${vec(TRAINING_STEP.outputs.sat)}\` and w_ran = \`${vec(TRAINING_STEP.outputs.ran)}\`. The correct next token is “sat”.`,
        },
        {
          type: "table",
          caption: `One training step (illustrative 2D example, learning rate η = ${TRAINING_STEP.learningRate})`,
          columns: ["Step", "Calculation", "Result"],
          rows: [
            ["1. Scores (logits)", "z_k = e · w_k", `z_sat = ${num(step.logits[0] ?? 0)}, z_ran = ${num(step.logits[1] ?? 0)}`],
            ["2. Probabilities", "p = softmax(z)", `p_sat = ${num(step.pSat, 3)}, p_ran = ${num(step.pRan, 3)}`],
            ["3. Loss", "L = −log p_sat", num(step.loss, 3)],
            ["4. Gradient for e", "∂L/∂e = Σ_k (p_k − y_k) · w_k", `\`${vec(step.gradient, 3)}\``],
            ["5. Update", "e ← e − η · ∂L/∂e", `\`${vec(step.updated, 3)}\``],
            ["6. Check", "recompute with the new e", `p_sat = ${num(step.newPSat, 3)}, L = ${num(step.newLoss, 3)}`],
          ],
        },
        {
          type: "paragraph",
          text: `In step 4, y_k is 1 for the correct token and 0 otherwise, so the gradient pulls e towards w_sat and pushes it away from w_ran. After one step the probability of the right answer rose from ${num(step.pSat, 3)} to ${num(step.newPSat, 3)} and the loss fell from ${num(step.loss, 3)} to ${num(step.newLoss, 3)}. A real model repeats this over billions of tokens, and the gradient arrives through many layers rather than one dot product. The principle is the same.`,
        },
        {
          type: "list",
          items: [
            "Sparse updates: rows for tokens absent from a batch get zero gradient. Optimisers with momentum, such as Adam, may still move them slightly from earlier steps.",
            "Repeated tokens: if a token appears several times in a batch, the gradients from every occurrence are added together.",
            "Rare tokens: a token seen only a handful of times gets very few updates, so its row stays close to its random starting point.",
          ],
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “embeddings are trained to put similar words together”",
          text: "No loss term asks for that. Training only rewards vectors that help predict the next token; similar tokens end up close because they are useful in similar ways.",
        },
        {
          type: "check",
          questions: [
            {
              question: "Where do an embedding table's values come from in a trained model?",
              options: ["They are written by linguists", "Random initial values, adjusted by gradient descent to reduce the training loss", "They are computed from the token IDs", "They are copied from a dictionary"],
              answer: 1,
              explanation: "Rows start random and change only through gradient updates; any structure in them is a side effect of the training objective.",
            },
          ],
        },
        {
          type: "related",
          items: [
            { label: "Training embeddings", href: "/learn/embeddings/implement#training", kind: "implement" },
          ],
        },
      ],
    },

    // 08
    {
      id: "vector-geometry",
      title: "Vector geometry and embedding spaces",
      objective: "Interpret distance and direction in an embedding space, and recognise the limits of 2D pictures of it.",
      blocks: [
        {
          type: "paragraph",
          text: "Each embedding is a point, or an arrow from the origin, in a d-dimensional space. Two geometric ideas are useful: how far apart two points are, and the direction you travel to get from one to the other.",
        },
        {
          type: "formula",
          caption: "Euclidean distance",
          expression: "dist(a, b) = ‖a − b‖ = √( Σ_i (a_i − b_i)² )",
          where: [
            { symbol: "a, b", meaning: "two vectors of the same length d" },
            { symbol: "a_i", meaning: "the i-th number in a" },
            { symbol: "‖v‖", meaning: "the length of v: the square root of the sum of its squared entries" },
          ],
        },
        {
          type: "table",
          caption: "Distance and cosine similarity from “cat”, using the example matrix",
          columns: ["Token", "Distance from cat", "Cosine similarity with cat"],
          rows: neighbours.map((entry) => [entry.token, num(entry.distance, 3), num(entry.cosine, 3)]),
        },
        {
          type: "paragraph",
          text: "In the example, “dog” is by far the nearest neighbour of “cat”, and the two verbs are far away. Cosine similarity is defined in the next section.",
        },
        {
          type: "vectors",
          caption: "A 2D picture of directions (made-up coordinates)",
          axisLabels: ["axis 1", "axis 2"],
          points: ANALOGY_POINTS,
          arrows: [
            { from: "man", to: "woman" },
            { from: "king", to: "queen", dashed: true },
          ],
          note: `Illustrative coordinates chosen so both arrows are the same offset, ${vec(manToWoman, 1)} and ${vec(kingToQueen, 1)}. So king − man + woman = ${vec(analogyResult, 1)}, exactly where queen is drawn.`,
        },
        {
          type: "paragraph",
          text: "Pictures like this made static word embeddings famous: in some trained word2vec models, king − man + woman lands near queen. In real embeddings the result is only approximately near the target, the input words themselves usually have to be excluded from the search for the claim to hold, and many analogies fail.",
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “a 2D plot shows the real embedding space”",
          text: "Real embeddings have hundreds of dimensions. 2D plots of them are made with projections such as PCA or t-SNE, which keep some relationships and distort others. Distances on such a plot are not the distances in the model.",
        },
        {
          type: "related",
          items: [
            { label: "3D vectors", href: "/learn/embeddings/experiment#vectors-3d", kind: "experiment" },
            { label: "4D vectors", href: "/learn/embeddings/experiment#vectors-4d", kind: "experiment" },
            { label: "Tesseract", href: "/learn/embeddings/experiment#tesseract", kind: "experiment" },
          ],
        },
      ],
    },

    // 09
    {
      id: "similarity",
      title: "Dot product and cosine similarity",
      objective: "Compute dot products and cosine similarities, and explain why cosine ignores vector length.",
      blocks: [
        {
          type: "formula",
          caption: "Dot product",
          expression: "a · b = Σ_i a_i · b_i = ‖a‖ ‖b‖ cos θ",
          where: [
            { symbol: "a · b", meaning: "multiply matching entries and add the results: one number" },
            { symbol: "θ", meaning: "the angle between the two vectors" },
            { symbol: "‖a‖, ‖b‖", meaning: "the lengths of the two vectors" },
          ],
        },
        {
          type: "formula",
          caption: "Cosine similarity",
          expression: "cos θ = (a · b) / (‖a‖ ‖b‖)",
          where: [
            { symbol: "cos θ", meaning: "a value from −1 (opposite directions) through 0 (perpendicular) to 1 (same direction)" },
            { symbol: "‖a‖ ‖b‖", meaning: "the product of the lengths; dividing by it removes the effect of length" },
          ],
        },
        {
          type: "vectors",
          caption: "Two vectors and the angle between them",
          axisLabels: ["x", "y"],
          points: [
            { label: "A", x: COSINE_A[0] ?? 0, y: COSINE_A[1] ?? 0 },
            { label: "B", x: COSINE_B[0] ?? 0, y: COSINE_B[1] ?? 0 },
          ],
          fromOrigin: true,
          angle: ["A", "B"],
          note: "Small whole-number vectors so the arithmetic can be done by hand.",
        },
        {
          type: "paragraph",
          text: `Worked example: A = ${vec(COSINE_A, 0)}, B = ${vec(COSINE_B, 0)}. The dot product is 1·3 + 3·1 = ${num(dot(COSINE_A, COSINE_B), 0)}. Each length is √(1² + 3²) = √10 ≈ ${num(norm(COSINE_A), 3)}. So cos θ = ${num(dot(COSINE_A, COSINE_B), 0)} / 10 = ${num(cosAB)}, and θ ≈ ${num(angleDegrees(COSINE_A, COSINE_B), 1)}°.`,
        },
        {
          type: "table",
          caption: "Length changes the dot product but not the cosine",
          columns: ["Pair", "Dot product", "Cosine similarity", "What changed"],
          rows: [
            ["A and B", num(dot(COSINE_A, COSINE_B), 0), num(cosAB), "—"],
            [`A and 2B = ${vec(B2, 0)}`, num(dot(COSINE_A, B2), 0), num(cosine(COSINE_A, B2)), "B doubled in length; same direction"],
            [`A and −A = ${vec(negA, 0)}`, num(dot(COSINE_A, negA), 0), num(cosine(COSINE_A, negA)), "Opposite direction"],
          ],
        },
        {
          type: "paragraph",
          text: `Back in 4 dimensions: cat · dog = ${num(dot(row("cat"), row("dog")))} and cos(cat, dog) = ${num(cosine(row("cat"), row("dog")), 3)}, while cos(cat, sat) = ${num(cosine(row("cat"), row("sat")), 3)}. Inside a Transformer, attention scores are scaled dot products (q · k / √d), not cosines, so vector length still matters there; cosine similarity is the usual choice when comparing embeddings from outside the model.`,
        },
        {
          type: "callout",
          tone: "note",
          title: "Zero vectors",
          text: "Cosine similarity is undefined for a vector of all zeros, such as this lesson's `<pad>` row, because it would divide by a length of 0.",
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “high cosine similarity means the same meaning”",
          text: "Cosine similarity measures how alike two vectors' directions are, nothing more. Words that appear in similar contexts, including opposites such as “hot” and “cold”, often have high similarity. It is evidence of related usage, not proof of equivalent meaning.",
        },
        {
          type: "check",
          questions: [
            {
              question: "Doubling the length of vector b changes…",
              options: ["the dot product a · b, but not the cosine similarity", "the cosine similarity, but not the dot product", "both", "neither"],
              answer: 0,
              explanation: "a · b = ‖a‖ ‖b‖ cos θ: the dot product doubles, while cosine divides the length back out.",
            },
          ],
        },
        {
          type: "related",
          items: [
            { label: "Similarity (2D)", href: "/learn/embeddings/experiment#similarity", kind: "experiment" },
            { label: "Similarity and nearest neighbours", href: "/learn/embeddings/implement#similarity", kind: "implement" },
          ],
        },
      ],
    },

    // 10
    {
      id: "transformer-input",
      title: "Embeddings in the Transformer input pipeline",
      objective: "Trace token IDs through the embedding layer to the first Transformer block, and explain why position must be added separately.",
      blocks: [
        {
          type: "flow",
          caption: "From text to the first Transformer block",
          steps: [
            { label: "Text", kind: "data", detail: "the cat and the dog" },
            { label: "Tokenizer", kind: "process" },
            { label: "Token IDs", kind: "data", detail: "T = 5" },
            { label: "Embedding lookup", kind: "process" },
            { label: "Token embeddings", kind: "data", detail: "5 × 4" },
            { label: "Add position vectors", kind: "process" },
            { label: "Input vectors", kind: "data", detail: "5 × 4" },
            { label: "Transformer blocks", kind: "process" },
          ],
          note: "For a batch, every shape gains a leading B: B × T token IDs become B × T × d vectors.",
        },
        {
          type: "paragraph",
          text: "The embedding lookup knows which token sits at each position, but not where it sits: the two “the” tokens receive identical vectors. Self-attention, covered in Module 04, also has no built-in sense of order. Position therefore has to be supplied separately, and Module 03 is devoted to how.",
        },
        {
          type: "formula",
          caption: "Combining token and position information (absolute, additive scheme)",
          expression: "x_i = E[t_i] + P[i]",
          where: [
            { symbol: "i", meaning: "the position in the sequence, counting from 0" },
            { symbol: "t_i", meaning: "the token ID at position i" },
            { symbol: "P[i]", meaning: "the position vector for position i, the same length d as the embedding" },
            { symbol: "x_i", meaning: "the vector the first Transformer block receives for position i" },
          ],
        },
        {
          type: "matrix",
          caption: "A learned position table P: one row per position",
          rowLabels: EXAMPLE_POSITIONS.map((_, position) => `position ${position}`),
          columnLabels: EXAMPLE_DIMENSIONS,
          values: EXAMPLE_POSITIONS,
          note: "Educational example: values made up and kept small for readability. In models with a learned position table, these rows are trained exactly like embedding rows.",
        },
        {
          type: "formula",
          caption: "Worked example: x = E[the] + P[i] for the two “the” tokens",
          expression: [
            `E[the] = ${vec(sentenceRows[0] ?? [])}`,
            `P[0]   = ${vec(EXAMPLE_POSITIONS[0] ?? [])}`,
            `x_0    = ${vec(theAt0)}`,
            "",
            `E[the] = ${vec(sentenceRows[3] ?? [])}`,
            `P[3]   = ${vec(EXAMPLE_POSITIONS[3] ?? [])}`,
            `x_3    = ${vec(theAt3)}`,
          ].join("\n"),
          where: [
            { symbol: "E[the]", meaning: "row 1 of the embedding matrix: identical at both positions" },
            { symbol: "P[0], P[3]", meaning: "rows 0 and 3 of the position table" },
            { symbol: "x_0, x_3", meaning: "what the first Transformer block receives at positions 0 and 3" },
          ],
        },
        {
          type: "paragraph",
          text: `After adding positions, the two “the” tokens differ: \`${vec(theAt0)}\` at position 0 and \`${vec(theAt3)}\` at position 3.`,
        },
        {
          type: "callout",
          tone: "note",
          title: "Not every model adds positions here",
          text: "Learned position tables (as in BERT and GPT-2) and the sinusoidal vectors of the original Transformer are added at the input. Rotary Position Embedding (RoPE), used by many recent models, instead rotates vectors inside attention and adds nothing at this point. The original Transformer also multiplied embeddings by √d before adding positions.",
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “the embedding already encodes word order”",
          text: "A token's embedding row is the same at every position. Order information comes only from the separate positional mechanism.",
        },
        {
          type: "check",
          questions: [
            {
              question: "The token “cat” appears at positions 2 and 7 of a sentence. Before any positional information is added, its two embedding vectors are…",
              options: ["different, because the positions differ", "identical: lookup depends only on the token ID", "orthogonal", "averaged together"],
              answer: 1,
              explanation: "Lookup reads the same row for the same ID, wherever it appears. Module 03 is about how position gets in.",
            },
          ],
        },
        {
          type: "related",
          items: [
            { label: "Positional information", href: "/learn/embeddings/implement#positions", kind: "implement" },
            { label: "The complete pipeline", href: "/learn/embeddings/implement#pipeline", kind: "implement" },
          ],
        },
      ],
    },

    // 11
    {
      id: "static-versus-contextual",
      title: "Static versus contextual representations",
      objective: "Distinguish a token's static embedding from the contextual hidden states the Transformer computes from it.",
      blocks: [
        {
          type: "paragraph",
          text: "The row in the embedding matrix is a static representation: one vector per token, identical in every sentence. Each Transformer block then mixes information between positions, so the vector at each position, its hidden state, increasingly reflects the surrounding text. Those hidden states are contextual representations.",
        },
        {
          type: "table",
          caption: "Which representations depend on context",
          columns: ["Representation", "Where it comes from", "Same for every occurrence of a token?", "Depends on surrounding tokens?"],
          rows: [
            ["Token embedding", "Row E[t] of the embedding matrix", "Yes", "No"],
            ["Embedding + position", "E[t] + P[i], the first block's input", "Only at the same position", "No"],
            ["Hidden state", "Output of a Transformer block", "No", "Yes, via attention"],
          ],
        },
        {
          type: "paragraph",
          text: "Take “bank” in “the river bank flooded” and “the bank approved the loan”. If “bank” is a single token, both sentences look up exactly the same row, a blend of every way “bank” was used in training. Only after attention layers have combined it with “river” or “loan” do the two hidden states separate into something closer to each sense.",
        },
        {
          type: "paragraph",
          text: "Static word-vector methods such as word2vec and GloVe produce only the first kind of representation. Language models such as BERT and GPT produce contextual hidden states, which is why they handle words with several meanings far better.",
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “the embedding is what the model understands about the word in this sentence”",
          text: "The embedding is only the starting point, the same in every sentence. What the model represents about a token in context lives in the hidden states computed by later layers.",
        },
        {
          type: "check",
          questions: [
            {
              question: "Which representation of “bank” differs between “river bank” and “bank loan”?",
              options: ["The static embedding row", "The token ID", "The contextual vector after attention layers", "None of them"],
              answer: 2,
              explanation: "The embedding row is static: one per token. Attention mixes in the surrounding tokens, so later vectors depend on context.",
            },
          ],
        },
      ],
    },

    // 12
    {
      id: "limitations",
      title: "Limitations and common misconceptions",
      objective: "Identify what embeddings cannot tell you, and correct the most common misreadings of them.",
      blocks: [
        {
          type: "list",
          items: [
            "Tied to one tokenizer and one model: a row only has meaning inside the model that learned it. Vectors from two models, or two training runs, cannot be compared directly.",
            "Subword pieces, not words: a word split into several tokens has no single embedding row; its meaning has to be assembled by later layers.",
            "Rare tokens are poorly trained: tokens seldom seen in training keep rows close to their random start, and can behave unpredictably.",
            "Reflects the training data: associations in the text, including social biases, are reflected in the geometry.",
            "Similarity is not equivalence: closeness reflects related usage, which includes opposites and loosely related terms.",
          ],
        },
        {
          type: "table",
          caption: "Common misconceptions",
          columns: ["Misconception", "What is actually true"],
          rows: [
            ["Token IDs carry meaning", "IDs are categorical labels; only the looked-up vectors are used in computation"],
            ["Each dimension has a human meaning", "Features are distributed across dimensions; single axes rarely mean anything nameable"],
            ["Embeddings are hand-designed", "Only the shape is chosen; values start random and are learned"],
            ["Lookup computes something", "Lookup only copies a stored row; it is identical wherever the token appears"],
            ["Embeddings include word order", "Position is added by a separate mechanism (Module 03)"],
            ["The embedding is the token's meaning in context", "Context-dependent meaning lives in later hidden states"],
            ["High cosine similarity means synonyms", "It means similar direction, often from similar usage"],
            ["A 2D plot shows the true space", "Projections from hundreds of dimensions distort distances"],
          ],
        },
        {
          type: "callout",
          tone: "caution",
          title: "Misconception: “understanding embeddings means understanding the model”",
          text: "The embedding layer is only the model's entry point. Most of what a language model computes happens in the attention and feed-forward layers covered in Modules 04 to 06.",
        },
      ],
    },
  ],
  summary: [
    "Token IDs are categorical labels; an embedding layer replaces each one with a learned vector the network can compute with.",
    "The embedding matrix E has V rows (vocabulary size) and d columns (embedding dimension); lookup copies row t for token ID t, which equals multiplying a one-hot vector by E.",
    "Embeddings start as small random values and are learned with the rest of the model: only rows used in a batch receive gradients.",
    "Distance, dot product and cosine similarity describe geometry; cosine ignores length, and high similarity means related usage, not equal meaning.",
    "Token embeddings carry no position; position is added separately, and contextual meaning emerges only in later hidden states.",
  ],
};
