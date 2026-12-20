import { formatNumber } from "../../lib/embeddings/vector-math";
import { multiHeadParameterCount } from "../../lib/attention/multi-head-cost";
import {
  CAUSAL_LEFT_PADDED,
  D_K,
  D_MODEL,
  D_V,
  FIG_ARCHITECTURE,
  FIG_ARCS,
  FIG_BLOCK,
  FIG_CONCAT,
  FIG_COST,
  FIG_DIMENSIONS,
  FIG_HEAD_COMPARE,
  FIG_HEAD_PIPELINE,
  FIG_HEAD_PROJECTIONS,
  FIG_HEAD_SOFTMAX,
  FIG_HEATMAPS,
  FIG_HERO,
  FIG_KV,
  FIG_MASKS,
  FIG_MATMUL,
  FIG_MIXING,
  FIG_MIXING_COMPARE,
  FIG_ONE_VERSUS_MANY,
  FIG_PACKED_WEIGHTS,
  FIG_PARALLEL,
  FIG_PARAMETERS,
  FIG_POSITION_PATHS,
  FIG_ROPE,
  FIG_SHAPE_FLOW,
  FIG_SPLIT,
  H1,
  H2,
  HEAD_DATA,
  HEADS,
  N,
  RESULT,
  TOKENS,
  WIDE,
} from "../multi-head-attention/lesson-figures";
import type { MultiHeadFigure } from "../multi-head-attention/figure-types";
import type { Lesson, LessonBlock, LessonChapter, LessonSection } from "./types";

/**
 * Learn content for Module 05: Multi-Head Attention.
 *
 * Every number and every figure is computed by lib/attention when this module loads (see
 * content/multi-head-attention/lesson-figures.ts); only the inputs are stored, and they are
 * hand-chosen 0/±1 matrices, not trained parameters. The two heads' different behaviour in the
 * worked example is built into those weights by construction.
 *
 * Sources (checked for this lesson): Vaswani et al. (2017) “Attention Is All You Need”, §3.1,
 * §3.2.1–3.2.3, §6.2 and Table 3; PyTorch documentation and source for torch.nn.MultiheadAttention
 * and torch.nn.functional.scaled_dot_product_attention (mask conventions, need_weights /
 * average_attn_weights, in_proj_weight, enable_gqa); Harvard NLP “The Annotated Transformer”
 * (MultiHeadedAttention); Hugging Face Transformers LlamaConfig (num_key_value_heads); Shazeer
 * (2019) “Fast Transformer Decoding: One Write-Head is All You Need”; Ainslie et al. (2023) “GQA:
 * Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints”; Michel et al.
 * (2019) “Are Sixteen Heads Really Better than One?”; Voita et al. (2019) “Analyzing Multi-Head
 * Self-Attention: Specialized Heads Do the Heavy Lifting, the Rest Can Be Pruned”.
 */

// ── Formatting ────────────────────────────────────────────────────────────────
/** A weight as a whole percentage, e.g. 0.5741 → “57%”. */
const percent = (weight: number) => `${Math.round(weight * 100)}%`;
const num = (value: number, digits = 3) => (Number.isInteger(value) ? formatNumber(value, 0) : formatNumber(value, digits));
const weightsOf = (row: readonly number[] | undefined) => (row ?? []).map((w, j) => `${TOKENS[j]} ${percent(w)}`).join(", ");
const strongest = (row: readonly number[] | undefined) => TOKENS[(row ?? []).indexOf(Math.max(...(row ?? [0])))] ?? "";
const figure = (f: MultiHeadFigure): LessonBlock => ({ type: "multiHead", figure: f });

const [T0, T1] = TOKENS;
const WIDE_ROW0 = WIDE.heads[0]?.weights[0];
const BASE = multiHeadParameterCount({ dModel: 512, heads: 8 });

// ── Chapter 1: Why multiple heads? ────────────────────────────────────────────
const SECTION_1: LessonSection = {
  id: "single-head-limits",
  title: "Limitations of single-head attention",
  objective: "Explain why one softmax per query forces a single attention head to blend everything it attends to.",
  blocks: [
    figure(FIG_HERO),
    {
      type: "paragraph",
      text: "Module 04 built one attention head: every token forms a query, compares it with every key, and turns the scores into one set of weights with softmax. Those weights then mix the value vectors into one output per token. Everything a token takes from the rest of the sequence passes through that single distribution.",
    },
    {
      type: "paragraph",
      text: "That is a real restriction. A token often needs several different things at once: which noun a pronoun refers to, which verb governs it, what came just before it. One softmax row can put weight on several tokens, but it must then average their value vectors into one blend. Weight given to one token is weight taken from another, because the row sums to 1.",
    },
    figure(FIG_ARCHITECTURE),
    {
      type: "paragraph",
      text: `The figure below makes this concrete with the worked example used throughout this lesson: ${N} tokens, d_model = ${D_MODEL}, ${HEADS} heads of dₖ = dᵥ = ${D_K}. The same projection weights are run twice: once as a single head of width ${D_MODEL}, once as ${HEADS} heads of width ${D_K}. For ${T0}, the single head produces one blend (${weightsOf(WIDE_ROW0)}). The two heads produce two clearly different distributions: head 1 puts most weight on ${strongest(H1.weights[0])} (${weightsOf(H1.weights[0])}) while head 2 prefers ${strongest(H2.weights[0])} (${weightsOf(H2.weights[0])}).`,
    },
    figure(FIG_ONE_VERSUS_MANY),
    {
      type: "paragraph",
      text: `Why does the single head blur them? With the same weights, its score for a query and a key is the sum of the two heads' scores, because a dot product over all ${D_MODEL} coordinates is the dot product over the first ${D_K} plus the dot product over the last ${D_K}. One softmax over that sum cannot express “head 1 wants ${T1}, head 2 wants ${T0}”: the two preferences are added together before any weights are formed.`,
    },
    {
      type: "callout",
      tone: "note",
      title: "Vaswani et al., §3.2.2",
      text: "“Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions. With a single attention head, averaging inhibits this.”",
    },
    {
      type: "check",
      questions: [
        {
          question: "Why can a single attention head not give a query two independent attention patterns?",
          options: [
            "Each query gets one softmax distribution over the keys, and the output is one weighted average of the values.",
            "A single head can only attend to the previous token.",
            "A single head has no value projection.",
            "Softmax rows in a single head do not sum to 1.",
          ],
          answer: 0,
          explanation: "One row of weights sums to 1 and produces one weighted average. Any second pattern has to share that same distribution.",
        },
      ],
    },
  ],
};

const SECTION_2: LessonSection = {
  id: "why-multiple-heads",
  title: "Why multi-head attention exists",
  objective: "State the multi-head formula and explain what running several smaller heads in parallel buys.",
  blocks: [
    {
      type: "paragraph",
      text: "Multi-head attention runs several attention heads side by side on the same input. Each head has its own learned projections, so each computes its own queries, keys and values, its own scores and its own softmax. Their outputs are then joined and passed through one more learned matrix, Wᴼ.",
    },
    {
      type: "formula",
      caption: "Multi-head attention (Vaswani et al., §3.2.2)",
      expression: "MultiHead(Q, K, V) = Concat(head₁, …, headₕ)·Wᴼ      where headᵢ = Attention(Q·Wqᵢ, K·Wkᵢ, V·Wvᵢ)",
      where: [
        { symbol: "h", meaning: `the number of heads; ${HEADS} in the worked example, 8 in the original Transformer` },
        { symbol: "Wqᵢ, Wkᵢ", meaning: "head i's learned query and key projections, each [d_model × dₖ]" },
        { symbol: "Wvᵢ", meaning: "head i's learned value projection, [d_model × dᵥ]" },
        { symbol: "Attention", meaning: "scaled dot-product attention from Module 04: softmax(Q·Kᵀ/√dₖ)·V" },
        { symbol: "Wᴼ", meaning: "the learned output projection, [h·dᵥ × d_model]" },
      ],
    },
    {
      type: "paragraph",
      text: "In self-attention Q, K and V in this formula are all the same input X, so head i computes Qᵢ = X·Wqᵢ, Kᵢ = X·Wkᵢ and Vᵢ = X·Wvᵢ. The paper's own words describe the move: “Instead of performing a single attention function with d_model-dimensional keys, values and queries, we found it beneficial to linearly project the queries, keys and values h times with different, learned linear projections to dₖ, dₖ and dᵥ dimensions.”",
    },
    figure(FIG_PARALLEL),
    {
      type: "paragraph",
      text: "The heads are narrower than a single full-width head: the original Transformer uses h = 8 heads with dₖ = dᵥ = d_model / h = 64 for d_model = 512. The paper notes that “due to the reduced dimension of each head, the total computational cost is similar to that of single-head attention with full dimensionality.” Section 13 checks this with exact counts.",
    },
    {
      type: "paragraph",
      text: "Did it help? In the paper's ablation (Table 3, rows A), which varies the number of heads while keeping the amount of computation constant, single-head attention scored 0.9 BLEU below the best setting on their English–German development set, and “quality also drops off with too many heads.” Several heads help, but more is not automatically better.",
    },
    {
      type: "check",
      questions: [
        {
          question: "In the original Transformer, what are dₖ and dᵥ when d_model = 512 and h = 8?",
          options: ["64 each: d_model / h", "512 each: every head is full width", "8 each: one per head", "4096 each: d_model × h"],
          answer: 0,
          explanation: "The paper uses dₖ = dᵥ = d_model / h = 64, so the heads together are as wide as one full-width head.",
        },
      ],
    },
  ],
};

const SECTION_3: LessonSection = {
  id: "learned-patterns",
  title: "Independent learned attention patterns",
  objective: "Read two heads' attention maps and explain where their differences come from, without assigning heads fixed roles.",
  blocks: [
    {
      type: "paragraph",
      text: `Because each head has its own projections, each head scores the same tokens differently. In the worked example, head 1 compares each token's first four features with a rearranged copy of the other tokens' first four, so ${T0} and ${T1} look most similar to each other. Head 2 compares the last four features with themselves, so every token scores highest against itself.`,
    },
    figure(FIG_HEATMAPS),
    figure(FIG_ARCS),
    {
      type: "callout",
      tone: "caution",
      title: "These patterns were designed, not learned",
      text: "The example's weights were chosen by hand so that the heads differ in a way you can check on paper. In a trained model, nobody assigns a head a job: every head's weights are learned from data, and the patterns that emerge are whatever reduced the training loss.",
    },
    {
      type: "paragraph",
      text: "Researchers have found heads in trained models whose patterns are easy to describe, such as attending to the previous token or to a syntactically related word. They have also found that many heads can be removed with little effect: Michel et al. (2019) report that “a large percentage of attention heads can be removed at test time without significantly impacting performance,” and Voita et al. (2019) found that a few specialised heads “do the heavy lifting.” Head patterns are learned, often redundant, and not guaranteed to have simple human-readable roles.",
    },
    {
      type: "check",
      questions: [
        {
          question: "Where do the differences between two heads' attention patterns come from?",
          options: [
            "Their different learned projection weights Wqᵢ, Wkᵢ and Wvᵢ.",
            "Each head is shown a different subset of the tokens.",
            "Each head uses a different softmax formula.",
            "A designer assigns each head a grammatical role before training.",
          ],
          answer: 0,
          explanation: "Every head sees every token and uses the same attention formula; only the learned projections differ.",
        },
      ],
    },
  ],
};

// ── Chapter 2: Head architecture ──────────────────────────────────────────────
const SECTION_4: LessonSection = {
  id: "head-dimensions",
  title: "Model dimensions and head dimensions",
  objective: "Compute dₖ and dᵥ from d_model and h, recognise invalid combinations, and trace every tensor shape.",
  blocks: [
    {
      type: "paragraph",
      text: "Four numbers fix the shapes of a multi-head layer: the model width d_model, the number of heads h, and each head's query/key width dₖ and value width dᵥ. The usual choice, used by the original Transformer, PyTorch's nn.MultiheadAttention and The Annotated Transformer, is dₖ = dᵥ = d_model / h. That requires d_model to divide evenly by h: PyTorch raises “embed_dim must be divisible by num_heads”, and The Annotated Transformer asserts d_model % h == 0.",
    },
    figure(FIG_DIMENSIONS),
    {
      type: "paragraph",
      text: "Splitting d_model evenly is a convention, not a law. dₖ and dᵥ only have to match the weight matrices; the library in this course accepts any whole dₖ and dᵥ when they are given explicitly. dₖ and dᵥ also need not be equal, because queries and keys are compared with each other while values are only mixed.",
    },
    figure(FIG_SHAPE_FLOW),
    {
      type: "table",
      caption: `The worked example's shapes (n = ${N}, d_model = ${D_MODEL}, h = ${HEADS}, dₖ = dᵥ = ${D_K})`,
      columns: ["Tensor", "Shape", "Here"],
      rows: [
        ["X", "[n × d_model]", `[${N} × ${D_MODEL}]`],
        ["Wq, Wk (packed)", "[d_model × h·dₖ]", `[${D_MODEL} × ${HEADS * D_K}]`],
        ["Wv (packed)", "[d_model × h·dᵥ]", `[${D_MODEL} × ${HEADS * D_V}]`],
        ["Qᵢ, Kᵢ (one head)", "[n × dₖ]", `[${N} × ${D_K}]`],
        ["Sᵢ, Aᵢ (one head)", "[n × n]", `[${N} × ${N}]`],
        ["headᵢ", "[n × dᵥ]", `[${N} × ${D_V}]`],
        ["Concat", "[n × h·dᵥ]", `[${N} × ${RESULT.concatenated[0]?.length ?? 0}]`],
        ["Wᴼ", "[h·dᵥ × d_model]", `[${HEADS * D_V} × ${D_MODEL}]`],
        ["Output", "[n × d_model]", `[${N} × ${RESULT.output[0]?.length ?? 0}]`],
      ],
    },
    {
      type: "check",
      questions: [
        {
          question: "A layer has d_model = 12 and h = 8, with dₖ and dᵥ left to default. What happens?",
          options: [
            "It is invalid: 12 does not divide evenly into 8 heads, so d_model / h is not a whole number.",
            "Each head gets dₖ = 1.5.",
            "The last head gets the leftover 4 features.",
            "dₖ is rounded up to 2 and the extra features are padded with zeros.",
          ],
          answer: 0,
          explanation: "The default dₖ = d_model / h must be a whole number. Choose h from {1, 2, 3, 4, 6, 12}, or give dₖ and dᵥ explicitly.",
        },
      ],
    },
  ],
};

const SECTION_5: LessonSection = {
  id: "head-projections",
  title: "Independent Q, K and V projections",
  objective: "Compute one head's queries, keys and values from the full input and its own projection matrices.",
  blocks: [
    {
      type: "paragraph",
      text: "Each head i owns three projection matrices: Wqᵢ and Wkᵢ of shape [d_model × dₖ] and Wvᵢ of shape [d_model × dᵥ]. They are applied to the same X as every other head's, and they read every one of its d_model features. Each head is a complete single-head attention from Module 04, with its own weights.",
    },
    figure(FIG_HEAD_PROJECTIONS),
    {
      type: "callout",
      tone: "caution",
      title: "Heads do not split the input",
      text: "A common misreading of “dₖ = d_model / h” is that head 1 sees the first dₖ features of each token, head 2 the next dₖ, and so on. It does not. Every head multiplies the whole token vector by its own matrix; what is divided among the heads is the width of the projected outputs. In this example head 1 happens to read only the first half of X because its hand-chosen weights are zero elsewhere; trained weights are dense.",
    },
    figure(FIG_MATMUL),
    {
      type: "paragraph",
      text: `Each entry of K₁ is one dot product of ${D_MODEL} numbers: a row of X times a column of Wk₁. Step through it above: the multiplications are listed one by one, and their sum is the entry. For example K₁[${T0}] = ${H1.key[0]?.map((v) => num(v)).join(", ")}: ${T0}'s first four features with neighbouring pairs swapped, which is exactly what this Wk₁ was built to do.`,
    },
    {
      type: "check",
      questions: [
        {
          question: "Which features of a token's vector does head 2's query projection read?",
          options: [
            "All d_model features: Wq₂ has d_model rows.",
            "Only features dₖ to 2·dₖ − 1.",
            "Only the features head 1 ignores.",
            "A random subset chosen at initialisation.",
          ],
          answer: 0,
          explanation: "Wqᵢ is [d_model × dₖ], so every head can use every input feature. Only the outputs are narrower.",
        },
      ],
    },
  ],
};

const SECTION_6: LessonSection = {
  id: "packed-projections",
  title: "Packed projections and head splitting",
  objective: "Explain why one wide matrix product computes every head's projections, and split its result into heads.",
  blocks: [
    {
      type: "paragraph",
      text: "Computing h separate products X·Wq_1, X·Wq₂, … is wasteful on hardware built for large matrix products. Instead the h matrices are placed side by side into one packed matrix Wq of shape [d_model × h·dₖ]. One product X·Wq then gives every head's queries at once: columns 0 to dₖ − 1 are head 1's, the next dₖ columns are head 2's, and so on.",
    },
    figure(FIG_PACKED_WEIGHTS),
    {
      type: "paragraph",
      text: "This works because matrix multiplication treats every output column separately: column c of X·W depends only on column c of W. So the columns of the packed product are exactly the columns each head would have computed alone. The library's tests check that splitting X·Wq gives the same numbers as each head's own X·Wqᵢ.",
    },
    figure(FIG_SPLIT),
    {
      type: "paragraph",
      text: "Splitting moves no numbers and computes nothing: it only decides which columns belong to which head. In PyTorch-style code this is a reshape from [batch, n, h·dₖ] to [batch, n, h, dₖ] followed by swapping the n and h axes, giving [batch, h, n, dₖ]: The Annotated Transformer writes view(nbatches, −1, h, d_k).transpose(1, 2). The library here returns the same thing as a list of h matrices.",
    },
    {
      type: "check",
      questions: [
        {
          question: "Why does one packed product X·Wq equal h separate products X·Wqᵢ?",
          options: [
            "Each output column of a matrix product depends only on the matching column of the right-hand matrix.",
            "Because softmax is applied afterwards.",
            "Because the heads share their weights.",
            "It does not: the packed product is an approximation.",
          ],
          answer: 0,
          explanation: "(X·W)[:, c] = X·W[:, c]. Placing the heads' matrices side by side therefore places their results side by side.",
        },
      ],
    },
  ],
};

const SECTION_7: LessonSection = {
  id: "per-head-attention",
  title: "Scaled dot-product attention in each head",
  objective: "Run scaled dot-product attention inside one head, and explain why the scale uses the head's dₖ.",
  blocks: [
    {
      type: "paragraph",
      text: `Once split, each head runs exactly the attention of Module 04 on its own slices: scores Sᵢ = Qᵢ·K_iᵀ, multiplied by 1/√dₖ, a softmax over each row, then Aᵢ·Vᵢ. The scale uses the head's own width: here dₖ = ${D_K}, so the multiplier is 1/√${D_K} = ${num(H1.scale)}, not 1/√${D_MODEL}. Each head's dot products are sums of dₖ terms, so dₖ is what sets their typical size.`,
    },
    figure(FIG_HEAD_PIPELINE),
    {
      type: "paragraph",
      text: `For ${T0}, head 1's scaled scores are ${H1.scaledScores[0]?.map((v) => num(v, 2)).join(", ")} and head 2's are ${H2.scaledScores[0]?.map((v) => num(v, 2)).join(", ")}. Each head's softmax normalises only its own row, so each head's weights sum to 1 on their own. Nothing in one head's softmax knows about the other head.`,
    },
    figure(FIG_HEAD_SOFTMAX),
    {
      type: "related",
      items: [
        { label: "Single-head softmax and scaling, step by step", href: "/learn/self-attention/experiment#softmax", kind: "experiment" },
        { label: "Implement scaled dot-product attention", href: "/learn/self-attention/implement#scaled-dot-product", kind: "implement" },
      ],
    },
    {
      type: "check",
      questions: [
        {
          question: "A head has dₖ = 64 inside a layer with d_model = 512. What is the default score multiplier?",
          options: ["1/√64 = 0.125", "1/√512 ≈ 0.044", "1/64", "1"],
          answer: 0,
          explanation: "Scores are dot products of dₖ-dimensional vectors, so the scale is 1/√dₖ with the head's dₖ.",
        },
      ],
    },
  ],
};

const SECTION_8: LessonSection = {
  id: "comparing-heads",
  title: "Comparing attention heads",
  objective: "Compare heads with descriptive measures, and recognise what such comparisons can and cannot show.",
  blocks: [
    {
      type: "paragraph",
      text: "Two simple measures help compare heads. Entropy measures how spread out one query's weights are: 0 bits when all the weight is on a single key, log₂ n bits when it is spread evenly. The cell-by-cell difference |A₁ − A₂| shows where two heads weigh the same key differently.",
    },
    figure(FIG_HEAD_COMPARE),
    {
      type: "paragraph",
      text: `In the example both heads are fairly spread out (the largest weight is about ${percent(Math.max(...HEAD_DATA.flatMap((h) => h.weights.flat())))}), because the scores are small and close together. They disagree most where head 1 points ${T0} and ${T1} at each other while head 2 keeps each token on itself. Larger score differences, which trained models often produce, give sharper weights.`,
    },
    {
      type: "callout",
      tone: "caution",
      title: "Do not average the heads away",
      text: "PyTorch's nn.MultiheadAttention returns attention weights averaged across heads by default (average_attn_weights=True); pass average_attn_weights=False to see each head separately. Averaging produces one tidy map that no head actually computed. And even per-head maps show where weight went, not why the model made its prediction (see Module 04, §09).",
    },
    {
      type: "check",
      questions: [
        {
          question: "A query's weights over 4 keys are [0.25, 0.25, 0.25, 0.25]. What is their entropy?",
          options: ["2 bits: the maximum for 4 keys, log₂ 4", "0 bits", "1 bit", "4 bits"],
          answer: 0,
          explanation: "Uniform weights over n keys have the largest possible entropy, log₂ n. Here log₂ 4 = 2.",
        },
      ],
    },
  ],
};

// ── Chapter 3: Combining heads ────────────────────────────────────────────────
const SECTION_9: LessonSection = {
  id: "concatenation",
  title: "Concatenating head outputs",
  objective: "Join h head outputs of [n × dᵥ] into one [n × h·dᵥ] matrix, and explain what concatenation does not do.",
  blocks: [
    {
      type: "paragraph",
      text: `Each head returns one output row per token, [n × dᵥ]. Concatenation places them side by side: token i's row from head 1, then token i's row from head 2, and so on. With ${HEADS} heads of width ${D_V} that gives [${N} × ${HEADS * D_V}], as wide as the model again.`,
    },
    figure(FIG_CONCAT),
    {
      type: "paragraph",
      text: "Concatenation is the exact inverse of the split in §06: in reshape terms, swap the h and n axes back and merge [n, h, dᵥ] into [n, h·dᵥ]. It does not combine anything. After it, each column still holds information from exactly one head. Combining the heads is the job of the next step.",
    },
    {
      type: "check",
      questions: [
        {
          question: "After concatenation, which head does column 5 of the worked example's Concat come from?",
          options: [`Head 2: columns ${D_V}–${2 * D_V - 1} hold head 2's output`, "Head 1", "Both heads, mixed", "Neither: concatenation creates new features"],
          answer: 0,
          explanation: `With dᵥ = ${D_V}, columns 0–${D_V - 1} are head 1's and columns ${D_V}–${2 * D_V - 1} are head 2's. Nothing is mixed until Wᴼ.`,
        },
      ],
    },
  ],
};

const SECTION_10: LessonSection = {
  id: "output-projection",
  title: "The output projection Wᴼ",
  objective: "Compute an output feature through Wᴼ, and explain why the layer needs it.",
  blocks: [
    {
      type: "paragraph",
      text: "The last step multiplies the concatenation by one learned matrix Wᴼ of shape [h·dᵥ × d_model]. Every output feature is a weighted sum over all h·dᵥ concatenated features, so it can combine what every head found. Wᴼ also returns the result to width d_model, which the residual connection needs: it adds the layer's output to its input, so both must have the same shape.",
    },
    figure(FIG_MIXING),
    {
      type: "paragraph",
      text: `Here Wᴼ was chosen so the arithmetic is easy to follow: output features o0–o3 are head₁ + head₂ and o4–o7 are head₁ − head₂, so each output feature reads exactly one feature from each head. For ${T0}: Concat = [${RESULT.concatenated[0]?.map((v) => num(v)).join(", ")}] and Output = [${RESULT.output[0]?.map((v) => num(v)).join(", ")}]. A trained Wᴼ has learned values in every entry.`,
    },
    figure(FIG_MIXING_COMPARE),
    {
      type: "paragraph",
      text: "Without Wᴼ, the heads would never interact inside the layer; each would only fill its own block of columns. Wᴼ is also why “one head versus many” is not just a reshuffle: concatenating h narrow heads and mixing them with Wᴼ is a different computation from one wide head followed by a projection, because each head applied its own softmax first (§01).",
    },
    {
      type: "check",
      questions: [
        {
          question: "Why must Wᴼ have d_model columns?",
          options: [
            "The output is added to the layer's input by the residual connection, which has width d_model.",
            "Softmax requires it.",
            "Each head needs one column.",
            "It does not; Wᴼ is optional and any width works.",
          ],
          answer: 0,
          explanation: "x + MultiHead(x) needs both terms to be [n × d_model].",
        },
      ],
    },
  ],
};

// ── Chapter 4: Masks, positions and scale ─────────────────────────────────────
const SECTION_11: LessonSection = {
  id: "masks",
  title: "Causal and padding masks in every head",
  objective: "Apply one mask to all heads, and handle a query that may attend to nothing.",
  blocks: [
    {
      type: "paragraph",
      text: "Masks work exactly as in Module 04, and every head receives the same one. A causal mask blocks every key after the query's position, so a decoder cannot look ahead; a padding mask blocks the filler positions added to make sequences in a batch the same length. The Annotated Transformer says it in one comment: “Same mask applied to all h heads.”",
    },
    figure(FIG_MASKS),
    {
      type: "paragraph",
      text: `Mask conventions differ between libraries, so check before reusing one. In this course and in PyTorch's scaled_dot_product_attention, true means “may attend”. In PyTorch's nn.MultiheadAttention it is the opposite: a True in attn_mask means the position “is not allowed to attend”, and a True in key_padding_mask means the key “will be ignored”. Hugging Face's attention_mask uses 1 for real tokens and 0 for padding.`,
    },
    {
      type: "paragraph",
      text: `A query whose every key is blocked has no valid softmax (0/0). In the last mask variant, ${T0} is padding and the mask is causal, so query ${T0} may attend to nothing. The library returns all-zero weights and outputs for that row in every head and flags it (fullyMaskedRows = ${CAUSAL_LEFT_PADDED.fullyMaskedRows.map(String).join(", ")}); after Wᴼ its output is just the output bias, or 0 without one. Such rows usually belong to padding tokens whose outputs are ignored anyway.`,
    },
    {
      type: "related",
      items: [{ label: "Combine causal and padding masks yourself", href: "/learn/self-attention/experiment#masks", kind: "experiment" }],
    },
    {
      type: "check",
      questions: [
        {
          question: "In PyTorch's nn.MultiheadAttention, what does True in key_padding_mask mean?",
          options: [
            "That key is padding and will be ignored.",
            "That key may be attended to.",
            "That key is the current token.",
            "That head is disabled.",
          ],
          answer: 0,
          explanation: "nn.MultiheadAttention uses True = ignore; scaled_dot_product_attention and this course use True = may attend.",
        },
      ],
    },
  ],
};

const SECTION_12: LessonSection = {
  id: "positions",
  title: "Positional encoding and RoPE in multi-head attention",
  objective: "Place additive positions and RoPE correctly in a multi-head layer, and see RoPE act inside each head.",
  blocks: [
    {
      type: "paragraph",
      text: "Attention itself ignores order: without a mask and without position information, reordering the tokens just reorders the outputs (Module 03). A multi-head layer gets position in one of two places, and only one method is used at a time.",
    },
    figure(FIG_POSITION_PATHS),
    {
      type: "paragraph",
      text: "Learned and sinusoidal position vectors are added to the token embeddings once, before the packed projection, so every head inherits them through X. RoPE instead rotates each head's queries and keys after the split, using that head's width dₖ: rotations act on pairs of coordinates, so each head's dₖ must be even. Values are never rotated. Because the rotations of a query at position m and a key at position n combine into a rotation by n − m, each head's scores depend on the offset between tokens.",
    },
    figure(FIG_ROPE),
    {
      type: "related",
      items: [{ label: "Rotate a query and a key with RoPE", href: "/learn/positional-encoding/experiment#rope", kind: "experiment" }],
    },
    {
      type: "check",
      questions: [
        {
          question: "In a multi-head layer with RoPE, which vectors are rotated?",
          options: ["Each head's Qᵢ and Kᵢ, after the split", "The embeddings X, before projection", "Each head's Vᵢ", "The concatenated output"],
          answer: 0,
          explanation: "RoPE rotates queries and keys per head so that scores depend on relative position. Values and outputs are not rotated.",
        },
      ],
    },
  ],
};

const SECTION_13: LessonSection = {
  id: "cost",
  title: "Parameters, computation and memory",
  objective: "Count a multi-head layer's parameters and multiplications, and identify which part grows with sequence length.",
  blocks: [
    {
      type: "paragraph",
      text: `A multi-head layer's parameters are its four weight matrices and their biases: d_model·h·(2dₖ + dᵥ) for Wq, Wk and Wv, plus h·dᵥ·d_model for Wᴼ. With dₖ = dᵥ = d_model / h that is 4·d_model² weights whatever h is: more heads means narrower heads, not more parameters. For the base Transformer (d_model = 512, h = 8) it is ${BASE.total.toLocaleString("en-US")} numbers including biases.`,
    },
    figure(FIG_PARAMETERS),
    {
      type: "paragraph",
      text: "The multiplications stay the same too, but one thing grows with h: every head builds its own n × n attention matrix, so a layer holds h·n² attention weights. Against sequence length the picture changes. The projections and Wᴼ grow like n, while the scores and A·V grow like n², and they dominate long sequences.",
    },
    figure(FIG_COST),
    {
      type: "callout",
      tone: "note",
      title: "What these counts leave out",
      text: "They count multiplications only: no additions, biases, softmax exponentials or memory traffic, and no batch (multiply by the batch size). Real speed depends on memory movement as much as arithmetic, which is why fused kernels such as FlashAttention compute attention in tiles without ever storing the n × n matrices.",
    },
    {
      type: "check",
      questions: [
        {
          question: "With dₖ = dᵥ = d_model / h, what happens to the parameter count when h doubles?",
          options: [
            "Nothing: the weights stay 4·d_model².",
            "It doubles.",
            "It halves.",
            "It grows with n².",
          ],
          answer: 0,
          explanation: "Twice as many heads, each half as wide: Wq, Wk, Wv and Wᴼ keep the same shape overall.",
        },
      ],
    },
  ],
};

const SECTION_14: LessonSection = {
  id: "transformer-block",
  title: "Multi-head attention in the Transformer block",
  objective: "Place multi-head attention in a Transformer block, and compare it with multi-query and grouped-query attention.",
  blocks: [
    {
      type: "paragraph",
      text: "A Transformer block has two sub-layers: multi-head attention, the only place where tokens exchange information, and a feed-forward network applied to each position separately. Each sits inside a residual connection with layer normalisation. Blocks are stacked: the original Transformer uses 6 in the encoder and 6 in the decoder.",
    },
    figure(FIG_BLOCK),
    {
      type: "paragraph",
      text: "The original Transformer uses multi-head attention in three ways (§3.2.3): self-attention in the encoder, where “all of the keys, values and queries come from the same place”; masked self-attention in the decoder, to “prevent leftward information flow”; and encoder–decoder attention, where “the queries come from the previous decoder layer, and the memory keys and values come from the output of the encoder.” The same layer serves all three; only the inputs and the mask change.",
    },
    {
      type: "paragraph",
      text: "When a decoder generates text one token at a time, it caches every earlier token's keys and values (the KV cache from Module 04) so they are not recomputed. With h heads that cache is large. Two variants shrink it by letting query heads share keys and values. Multi-query attention (Shazeer, 2019) uses one key/value head for all query heads: “the keys and values are shared across all of the different attention ‘heads’”. Grouped-query attention (Ainslie et al., 2023) uses an intermediate number of key/value heads, each shared by a group of query heads.",
    },
    figure(FIG_KV),
    {
      type: "paragraph",
      text: "Each query head still has its own queries, so the heads still produce different patterns; they just read the same keys and values within a group. Hugging Face's Llama configuration expresses the whole family with one setting, num_key_value_heads: equal to the number of attention heads gives MHA, 1 gives MQA, anything in between gives GQA. PyTorch's scaled_dot_product_attention can run GQA directly with enable_gqa=True.",
    },
    {
      type: "check",
      questions: [
        {
          question: "A model has 32 query heads and num_key_value_heads = 8. What kind of attention is it?",
          options: [
            "Grouped-query attention: each key/value head is shared by 4 query heads.",
            "Multi-head attention: every query head has its own keys and values.",
            "Multi-query attention: one key/value head for all.",
            "Invalid: the counts must be equal.",
          ],
          answer: 0,
          explanation: "Between 1 and the number of query heads is GQA; 32 / 8 = 4 query heads per group.",
        },
      ],
    },
  ],
};

const SECTIONS: readonly LessonSection[] = [
  SECTION_1,
  SECTION_2,
  SECTION_3,
  SECTION_4,
  SECTION_5,
  SECTION_6,
  SECTION_7,
  SECTION_8,
  SECTION_9,
  SECTION_10,
  SECTION_11,
  SECTION_12,
  SECTION_13,
  SECTION_14,
];

const CHAPTERS: readonly LessonChapter[] = [
  { title: "Why multiple heads?", sectionIds: ["single-head-limits", "why-multiple-heads", "learned-patterns"] },
  { title: "Head architecture", sectionIds: ["head-dimensions", "head-projections", "packed-projections", "per-head-attention", "comparing-heads"] },
  { title: "Combining heads", sectionIds: ["concatenation", "output-projection"] },
  { title: "Masks, positions and scale", sectionIds: ["masks", "positions", "cost", "transformer-block"] },
];

// ── Links to this module's Experiment explorers and Implement lessons ─────────────

const LAB = "/learn/multi-head-attention/experiment";
const COURSE = "/learn/multi-head-attention/implement";
type LabLink = { label: string; href: string; kind: "experiment" | "implement" };

/** Per section: the explorers and course lessons that practise it. Each section gets them as one “related” block before its check. */
const LAB_LINKS: Readonly<Record<string, readonly LabLink[]>> = {
  "head-dimensions": [
    { label: "Try any d_model, h, dₖ and dᵥ and see every shape", href: `${LAB}#shapes`, kind: "experiment" },
    { label: "Implement the configuration and its validation", href: `${COURSE}#configuration`, kind: "implement" },
  ],
  "head-projections": [
    { label: "Edit X and the weights; compute each head separately", href: `${LAB}#projections`, kind: "experiment" },
    { label: "Implement independent head projections", href: `${COURSE}#head-projections`, kind: "implement" },
  ],
  "packed-projections": [
    { label: "Watch a packed product split into heads", href: `${LAB}#projections`, kind: "experiment" },
    { label: "Implement splitHeads", href: `${COURSE}#split-heads`, kind: "implement" },
    { label: "Implement packed projections and prove the equivalence", href: `${COURSE}#packed-projections`, kind: "implement" },
  ],
  "per-head-attention": [
    { label: "Step through one head for any query", href: `${LAB}#head`, kind: "experiment" },
    { label: "Implement attention in every head", href: `${COURSE}#attention-per-head`, kind: "implement" },
  ],
  "comparing-heads": [{ label: "Compare heads on longer sequences", href: `${LAB}#compare`, kind: "experiment" }],
  concatenation: [
    { label: "Concatenate heads and compare with averaging", href: `${LAB}#output`, kind: "experiment" },
    { label: "Implement concatenateHeads", href: `${COURSE}#concatenation`, kind: "implement" },
  ],
  "output-projection": [
    { label: "Edit Wᴼ and the bias; see each head's share", href: `${LAB}#output`, kind: "experiment" },
    { label: "Implement the output projection", href: `${COURSE}#output-projection`, kind: "implement" },
  ],
  masks: [
    { label: "Causal, padding and fully masked rows in one head", href: `${LAB}#head`, kind: "experiment" },
    { label: "Implement shared masks and fully masked rows", href: `${COURSE}#masks`, kind: "implement" },
  ],
  positions: [
    { label: "Switch between none, sinusoidal, learned and RoPE", href: `${LAB}#pipeline`, kind: "experiment" },
    { label: "Implement additive positions and per-head RoPE", href: `${COURSE}#positions`, kind: "implement" },
  ],
  cost: [
    { label: "Count parameters, multiplications and memory", href: `${LAB}#shapes`, kind: "experiment" },
    { label: "Implement the cost formulas", href: `${COURSE}#cost`, kind: "implement" },
  ],
  "transformer-block": [
    { label: "Run the complete layer and inspect every stage", href: `${LAB}#pipeline`, kind: "experiment" },
    { label: "Implement the complete multi-head layer", href: `${COURSE}#complete-layer`, kind: "implement" },
  ],
};

/** The section with its lab links inserted before its first knowledge check (or at the end). */
function withLabLinks(section: LessonSection): LessonSection {
  const items = LAB_LINKS[section.id];
  if (!items) return section;
  const at = section.blocks.findIndex((block) => block.type === "check");
  const index = at === -1 ? section.blocks.length : at;
  return { ...section, blocks: [...section.blocks.slice(0, index), { type: "related", items }, ...section.blocks.slice(index)] };
}

export const multiHeadAttentionLesson: Lesson = {
  moduleId: "multi-head-attention",
  sections: SECTIONS.map(withLabLinks),
  chapters: CHAPTERS,
  summary: [
    "One attention head gives each query one softmax distribution, so everything it gathers is blended into one average; multi-head attention runs h heads in parallel, each with its own distribution.",
    "headᵢ = Attention(X·Wqᵢ, X·Wkᵢ, X·Wvᵢ) and MultiHead = Concat(head_1, …, headₕ)·Wᴼ. Every head reads the whole input; what is divided is the width of the projections.",
    "Usually dₖ = dᵥ = d_model / h, which needs d_model divisible by h. The packed product X·Wq computes every head at once, and splitting only selects columns.",
    "Each head is the single-head scaled dot-product attention of Module 04, scaled by 1/√dₖ with the head's own dₖ and given the same mask as every other head.",
    "Concatenation only places heads side by side; Wᴼ mixes them and returns to d_model for the residual connection.",
    "Additive positions enter once before the projections; RoPE rotates each head's Qᵢ and Kᵢ after the split.",
    "With dₖ = d_model / h the parameters (4·d_model² weights) and multiplications do not depend on h, but every head stores its own n × n attention matrix; attention cost grows like n².",
    "Head patterns are learned, often redundant, and not guaranteed to be interpretable. MQA and GQA share keys and values across query heads to shrink the KV cache.",
  ],
};
