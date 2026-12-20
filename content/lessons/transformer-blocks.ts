import { formatNumber } from "../../lib/embeddings/vector-math";
import type { LlmFigure } from "../llm/figure-types";
import {
  FIG_BLOCK,
  FIG_BLOCK_FLOW,
  FIG_COST,
  FIG_DROPOUT,
  FIG_FFN,
  FIG_FFN_VECTORS,
  FIG_GELU,
  FIG_LAYERNORM,
  FIG_LINEAR,
  FIG_LN_TOKENS,
  FIG_PARAMS,
  FIG_POST_LN,
  FIG_PRE_LN,
  FIG_PRE_POST,
  FIG_RELU,
  FIG_RESIDUAL,
  FIG_RMSNORM,
  FIG_SILU,
  FIG_STACK,
  FIG_STACK_SCALE,
  FIG_SWIGLU,
  FIG_GELU_GAP,
  GELU_GAP_MAX,
  LN,
  MODEL_COUNTS,
} from "../transformer-blocks/lesson-figures";
import type { Lesson, LessonBlock, LessonChapter, LessonSection } from "./types";

/**
 * Learn content for Module 06: Transformer Blocks. Every number and figure is computed by
 * lib/transformer (and lib/attention for the attention sub-layer) when this module loads; only the
 * inputs in content/transformer-blocks/example-data.ts are stored, and they are hand-made.
 *
 * Sources (checked for this lesson): Vaswani et al. (2017) “Attention Is All You Need”, §3.1, §3.3,
 * §5.4; Ba, Kiros & Hinton (2016) “Layer Normalization”; Zhang & Sennrich (2019) “Root Mean Square
 * Layer Normalization”; Hendrycks & Gimpel (2016) “Gaussian Error Linear Units (GELUs)”;
 * Ramachandran, Zoph & Le (2017) “Searching for Activation Functions”; Shazeer (2020) “GLU Variants
 * Improve Transformer”; Xiong et al. (2020) “On Layer Normalization in the Transformer
 * Architecture”; He et al. (2016) “Deep Residual Learning”; Srivastava et al. (2014) “Dropout”;
 * Radford et al. (2019) GPT-2 report; Touvron et al. (2023) “LLaMA”; PyTorch documentation for
 * torch.nn.LayerNorm, torch.nn.RMSNorm, torch.nn.GELU (approximate="none" | "tanh"), torch.nn.SiLU
 * and torch.nn.Dropout.
 */

const figure = (f: LlmFigure): LessonBlock => ({ type: "llm", figure: f });
const LAB = "/learn/transformer-blocks/experiment";
const COURSE = "/learn/transformer-blocks/implement";
const count = (v: number) => formatNumber(v, 0);
const [BASE, GPT2, LLAMA] = MODEL_COUNTS;

const SECTION_1: LessonSection = {
  id: "block-architecture",
  title: "The Transformer block",
  objective: "Name the four parts of a Transformer block and trace the shape [n × d_model] through it.",
  blocks: [
    figure(FIG_BLOCK),
    {
      type: "paragraph",
      text: "A Transformer is a stack of identical-shape blocks. Each block has two sub-layers: multi-head self-attention (Module 05), which lets every token gather information from the others, and a feed-forward network (FFN), which transforms every token on its own. Each sub-layer is wrapped in a residual connection (its output is added to its input) and a normalisation (LayerNorm or RMSNorm).",
    },
    {
      type: "paragraph",
      text: "The shape never changes: a block reads [n × d_model] and writes [n × d_model]. That is what lets blocks be stacked dozens of times, and why the vector each token carries through the stack is called the residual stream: each block reads it and adds an update to it.",
    },
    figure(FIG_BLOCK_FLOW),
    {
      type: "formula",
      caption: "A Pre-LN block (the arrangement of GPT-2 and most modern LLMs)",
      expression: "h = x + MHA(LN₁(x))\ny = h + FFN(LN₂(h))",
      where: [
        { symbol: "x, h, y", meaning: "the residual stream before, between and after the sub-layers, each [n × d_model]" },
        { symbol: "MHA", meaning: "multi-head self-attention (Module 05)" },
        { symbol: "LN₁, LN₂", meaning: "two separate normalisation layers with their own learned γ and β" },
      ],
    },
    {
      type: "related",
      items: [
        { label: "Run a complete block with your own settings", href: `${LAB}#block`, kind: "experiment" },
        { label: "Implement Pre-LN blocks", href: `${COURSE}#pre-ln`, kind: "implement" },
      ],
    },
    {
      type: "check",
      questions: [
        {
          question: "Which part of a Transformer block lets a token use information from other tokens?",
          options: ["Multi-head self-attention", "The feed-forward network", "LayerNorm", "The residual addition"],
          answer: 0,
          explanation: "The FFN, the normalisations and the residual additions all work on each token row separately. Only attention mixes rows.",
        },
      ],
    },
  ],
};

const SECTION_2: LessonSection = {
  id: "linear-layers",
  title: "Linear transformations",
  objective: "Compute y = x·W + b for every token row and state its shapes.",
  blocks: [
    {
      type: "paragraph",
      text: "Almost every learned operation in a block is a linear layer: multiply each token row by a weight matrix and add a bias. Output feature j is the dot product of the row with column j of W, plus b_j. The same W and b are used for every token, so a layer of [d_in × d_out] weights handles sequences of any length.",
    },
    {
      type: "formula",
      caption: "A linear layer",
      expression: "y = x · W + b      [n × d_in] · [d_in × d_out] + [d_out] → [n × d_out]",
      where: [
        { symbol: "W", meaning: "the weights, one column per output feature" },
        { symbol: "b", meaning: "the bias, added to every row (optional)" },
      ],
    },
    figure(FIG_LINEAR),
    {
      type: "paragraph",
      text: "Two linear layers in a row are still one linear layer: x·W₁·W₂ = x·(W₁W₂). Stacking them adds no expressive power. That is why the FFN needs a nonlinear activation between its two linear layers, and why the attention sub-layer's softmax matters too.",
    },
    {
      type: "related",
      items: [{ label: "Implement linear layers", href: `${COURSE}#linear`, kind: "implement" }],
    },
    {
      type: "check",
      questions: [
        {
          question: "x is [5 × 8] and W is [8 × 3]. What is the shape of x·W + b, and how long is b?",
          options: ["[5 × 3], b has 3 values", "[8 × 3], b has 8 values", "[5 × 8], b has 5 values", "[3 × 5], b has 3 values"],
          answer: 0,
          explanation: "One row per token (5) and one column per output feature (3); the bias has one value per output feature.",
        },
      ],
    },
  ],
};

const SECTION_3: LessonSection = {
  id: "feed-forward",
  title: "Feed-forward networks",
  objective: "Describe the FFN's expand–activate–project structure and explain why it is applied to each token separately.",
  blocks: [
    {
      type: "paragraph",
      text: "The FFN is a two-layer network applied to every token on its own: expand the d_model features to a wider hidden layer of d_ff features, apply a nonlinearity, and project back to d_model. The original Transformer used d_model = 512 and d_ff = 2048 (4×); GPT-2 keeps the same ratio.",
    },
    {
      type: "formula",
      caption: "The position-wise feed-forward network (Vaswani et al., §3.3)",
      expression: "FFN(x) = act(x·W₁ + b₁) · W₂ + b₂\n[n × d_model] → [n × d_ff] → [n × d_model]",
      where: [
        { symbol: "W₁, b₁", meaning: "expansion: [d_model × d_ff] and [d_ff]" },
        { symbol: "act", meaning: "ReLU in the original Transformer, GELU in BERT and GPT-2" },
        { symbol: "W₂, b₂", meaning: "projection back: [d_ff × d_model] and [d_model]" },
      ],
    },
    figure(FIG_FFN),
    figure(FIG_FFN_VECTORS),
    {
      type: "paragraph",
      text: "Attention decides which information each token gathers; the FFN then transforms each token's vector, using most of the block's parameters to do it. Because it works on each token separately, it is equally happy with 3 tokens or 3,000.",
    },
    {
      type: "related",
      items: [
        { label: "Inspect expansion, activation and projection", href: `${LAB}#ffn`, kind: "experiment" },
        { label: "Implement feed-forward networks", href: `${COURSE}#ffn`, kind: "implement" },
      ],
    },
    {
      type: "check",
      questions: [
        {
          question: "Why does the FFN need an activation between W₁ and W₂?",
          options: [
            "Without it, x·W₁·W₂ equals x·(W₁W₂), a single linear layer",
            "To make the output sum to 1",
            "To mix information between tokens",
            "To normalise each token",
          ],
          answer: 0,
          explanation: "A composition of linear maps is linear; the nonlinearity is what lets the network represent more than one matrix product.",
        },
      ],
    },
  ],
};

const SECTION_4: LessonSection = {
  id: "relu",
  title: "ReLU",
  objective: "Apply ReLU and explain what it does to negative hidden values.",
  blocks: [
    figure(FIG_RELU),
    {
      type: "paragraph",
      text: "ReLU(x) = max(0, x) passes positive values unchanged and replaces negative ones with 0. In the worked example the FFN's W₁ copies each feature twice, once as +x and once as −x; ReLU keeps whichever is positive, and W₂ recombines them. With these hand-made weights the whole FFN returns exactly ½·x, which makes every number checkable on paper.",
    },
    {
      type: "paragraph",
      text: "ReLU is cheap and its gradient is simply 0 or 1, but a hidden unit that only ever sees negative inputs outputs 0 for every token and stops learning (a “dead” unit). The smooth activations in the next two sections avoid that hard cut-off.",
    },
    {
      type: "related",
      items: [
        { label: "Compare activations on your own inputs", href: `${LAB}#activations`, kind: "experiment" },
        { label: "Implement activation functions", href: `${COURSE}#activations`, kind: "implement" },
      ],
    },
    {
      type: "check",
      questions: [
        {
          question: "ReLU([−2, 0, 3]) = ?",
          options: ["[0, 0, 3]", "[2, 0, 3]", "[−2, 0, 3]", "[0, 0, 1]"],
          answer: 0,
          explanation: "Negative values become 0; 0 and positive values are unchanged.",
        },
      ],
    },
  ],
};

const SECTION_5: LessonSection = {
  id: "gelu",
  title: "GELU",
  objective: "Distinguish exact GELU from its tanh approximation and describe its shape.",
  blocks: [
    figure(FIG_GELU),
    {
      type: "formula",
      caption: "Exact GELU and the tanh approximation",
      expression: "GELU(x) = x · Φ(x) = ½ x (1 + erf(x / √2))\nGELU_tanh(x) = ½ x (1 + tanh(√(2/π) · (x + 0.044715 x³)))",
      where: [
        { symbol: "Φ(x)", meaning: "the standard normal cumulative distribution function" },
        { symbol: "erf", meaning: "the error function (computed here to about 1e-15, since JavaScript has no Math.erf)" },
      ],
    },
    {
      type: "paragraph",
      text: `GELU (Hendrycks & Gimpel, 2016) multiplies x by the probability that a standard normal value is below x. Large positive values pass almost unchanged, large negative ones go to 0, and around 0 the curve bends smoothly, dipping slightly below 0 near x ≈ −0.75. BERT and GPT-2 use GELU. Their code used the tanh approximation, which was faster to evaluate; PyTorch offers both (approximate="none" or "tanh"). On [−6, 6] the two differ by at most ${GELU_GAP_MAX.toExponential(2)}: small, but not zero, so a model should be run with the variant it was trained with.`,
    },
    figure(FIG_GELU_GAP),
    {
      type: "check",
      questions: [
        {
          question: "What is the difference between exact GELU and the tanh version?",
          options: [
            "The tanh version approximates Φ(x) with a tanh formula; the curves differ by less than 0.001",
            "They are the same function written two ways",
            "The tanh version is ReLU",
            "Exact GELU is only used in training",
          ],
          answer: 0,
          explanation: "Same shape, slightly different numbers; PyTorch's approximate argument chooses between them.",
        },
      ],
    },
  ],
};

const SECTION_6: LessonSection = {
  id: "silu-swiglu",
  title: "SiLU and SwiGLU",
  objective: "Compute SiLU and describe the gated SwiGLU feed-forward network used by LLaMA.",
  blocks: [
    figure(FIG_SILU),
    {
      type: "paragraph",
      text: "SiLU(x) = x·σ(x), also called Swish (Ramachandran et al., 2017), looks like GELU: smooth, close to x for large values, slightly negative for small negative ones. Its gate σ(x) is the logistic sigmoid instead of Φ.",
    },
    {
      type: "formula",
      caption: "SwiGLU (Shazeer, 2020; LLaMA's convention)",
      expression: "SwiGLU(x) = (SiLU(x·W_gate) ⊙ (x·W_up)) · W_down",
      where: [
        { symbol: "W_gate, W_up", meaning: "two separate expansions, each [d_model × d_ff] (LLaMA's w1 and w3)" },
        { symbol: "⊙", meaning: "element-wise product: the gate scales each “up” feature" },
        { symbol: "W_down", meaning: "projection back, [d_ff × d_model] (LLaMA's w2); no biases" },
      ],
    },
    figure(FIG_SWIGLU),
    {
      type: "paragraph",
      text: "A gated linear unit computes two projections and lets one control the other, feature by feature. SwiGLU has three weight matrices instead of two, so models reduce d_ff to about (8/3)·d_model to keep the parameter count: LLaMA-7B uses d_model = 4096 and d_ff = 11008.",
    },
    {
      type: "related",
      items: [
        { label: "Compare a standard FFN and SwiGLU", href: `${LAB}#ffn`, kind: "experiment" },
        { label: "Implement SwiGLU", href: `${COURSE}#swiglu`, kind: "implement" },
      ],
    },
    {
      type: "check",
      questions: [
        {
          question: "In SwiGLU, what does SiLU act on?",
          options: ["Only the gate branch x·W_gate", "Both branches", "The output of W_down", "The input x before any projection"],
          answer: 0,
          explanation: "SiLU(x·W_gate) is multiplied element-wise with the un-activated x·W_up, then projected with W_down.",
        },
      ],
    },
  ],
};

const SECTION_7: LessonSection = {
  id: "residual-connections",
  title: "Residual connections",
  objective: "Explain what a residual connection adds and why it helps deep stacks train.",
  blocks: [
    figure(FIG_RESIDUAL),
    {
      type: "formula",
      caption: "A residual connection (He et al., 2016)",
      expression: "output = x + Sublayer(x)",
      where: [{ symbol: "Sublayer", meaning: "attention or the FFN (plus normalisation, depending on the arrangement)" }],
    },
    {
      type: "paragraph",
      text: "Each sub-layer computes an update that is added to its input instead of replacing it. Information in x reaches the output unchanged unless the sub-layer changes it, and the gradient of the output with respect to x always includes the identity, so signals can travel through dozens of blocks during training. The shapes must match, which is one reason every sub-layer returns [n × d_model].",
    },
    {
      type: "related",
      items: [
        { label: "Inspect original, transformed and combined vectors", href: `${LAB}#residual`, kind: "experiment" },
        { label: "Implement residual connections", href: `${COURSE}#residual`, kind: "implement" },
      ],
    },
    {
      type: "check",
      questions: [
        {
          question: "x = [1, 2] and the sub-layer outputs [0.5, −2]. What does the residual connection produce?",
          options: ["[1.5, 0]", "[0.5, −2]", "[1, 2]", "[0.5, −4]"],
          answer: 0,
          explanation: "Element-wise addition: [1 + 0.5, 2 − 2].",
        },
      ],
    },
  ],
};

const SECTION_8: LessonSection = {
  id: "layer-norm",
  title: "LayerNorm",
  objective: "Normalise a token row with LayerNorm and explain that it works within each token, not across the sequence.",
  blocks: [
    {
      type: "formula",
      caption: "LayerNorm (Ba et al., 2016), for one token row x of d features",
      expression: "μ = (1/d) Σᵢ xᵢ      σ² = (1/d) Σᵢ (xᵢ − μ)²\nLN(x)ᵢ = (xᵢ − μ) / √(σ² + ε) · γᵢ + βᵢ",
      where: [
        { symbol: "μ, σ²", meaning: "the mean and (biased) variance of THIS token's features" },
        { symbol: "ε", meaning: "a small constant (PyTorch default 10⁻⁵) so a constant row does not divide by 0" },
        { symbol: "γ, β", meaning: "learned per-feature scale and shift, initialised to 1 and 0" },
      ],
    },
    figure(FIG_LAYERNORM),
    figure(FIG_LN_TOKENS),
    {
      type: "paragraph",
      text: `For t₀ = [1, 2, 3, 4], μ = ${LN.means[0]} and σ² = ${LN.variances[0]}; for t₁ = [2, 0, −2, 0], μ = ${LN.means[1]} and σ² = ${LN.variances[1]}. Each row is normalised using only its own numbers, so a token's result never depends on the other tokens, the sequence length or the batch. That is the key difference from batch normalisation, and why LayerNorm works the same during training and inference.`,
    },
    {
      type: "related",
      items: [
        { label: "Inspect means, variances, ε, γ and β", href: `${LAB}#norms`, kind: "experiment" },
        { label: "Implement LayerNorm", href: `${COURSE}#layer-norm`, kind: "implement" },
      ],
    },
    {
      type: "check",
      questions: [
        {
          question: "Over which numbers does LayerNorm compute its mean and variance in a Transformer?",
          options: ["The d_model features of one token", "The same feature across all tokens", "Every number in the batch", "The tokens of one sentence, per feature"],
          answer: 0,
          explanation: "Each token row is normalised over its own features.",
        },
      ],
    },
  ],
};

const SECTION_9: LessonSection = {
  id: "rms-norm",
  title: "RMSNorm",
  objective: "Compute RMSNorm and contrast it with LayerNorm.",
  blocks: [
    {
      type: "formula",
      caption: "RMSNorm (Zhang & Sennrich, 2019)",
      expression: "RMS(x) = √((1/d) Σᵢ xᵢ² + ε)      RMSNorm(x)ᵢ = xᵢ / RMS(x) · γᵢ",
      where: [
        { symbol: "RMS(x)", meaning: "the root mean square of the token's features (no mean subtracted)" },
        { symbol: "γ", meaning: "learned per-feature scale; there is no β" },
      ],
    },
    figure(FIG_RMSNORM),
    {
      type: "paragraph",
      text: "RMSNorm drops the mean subtraction and the shift β. It only rescales each token to a fixed root mean square, which is cheaper and, in practice, works as well for Transformers. LLaMA uses RMSNorm with ε = 10⁻⁶ before every sub-layer.",
    },
    {
      type: "check",
      questions: [
        {
          question: "What does RMSNorm leave out compared with LayerNorm?",
          options: ["Subtracting the mean, and the shift β", "The scale γ", "ε", "The division"],
          answer: 0,
          explanation: "RMSNorm divides by the root mean square and multiplies by γ only.",
        },
      ],
    },
  ],
};

const SECTION_10: LessonSection = {
  id: "pre-ln",
  title: "Pre-LN blocks",
  objective: "Compute a Pre-LN block and explain why it trains more easily in deep stacks.",
  blocks: [
    figure(FIG_PRE_LN),
    {
      type: "paragraph",
      text: "In Pre-LN, each sub-layer normalises its own input and adds its output back to the unnormalised stream. The residual path from the first block to the last is never interrupted by a normalisation, so gradients flow straight through. Xiong et al. (2020) showed that this removes the need for a careful learning-rate warm-up; GPT-2 and almost all modern LLMs use Pre-LN, with one final normalisation after the last block.",
    },
    {
      type: "related",
      items: [
        { label: "Compare Pre-LN and Post-LN numbers", href: `${LAB}#pre-post`, kind: "experiment" },
        { label: "Implement Pre-LN blocks", href: `${COURSE}#pre-ln`, kind: "implement" },
      ],
    },
    {
      type: "check",
      questions: [
        {
          question: "In a Pre-LN block, what is added to x in the first residual connection?",
          options: ["MHA(LN₁(x))", "LN₁(x + MHA(x))", "LN₁(x)", "MHA(x)"],
          answer: 0,
          explanation: "h = x + MHA(LN₁(x)): normalise, attend, then add to the unnormalised x.",
        },
      ],
    },
  ],
};

const SECTION_11: LessonSection = {
  id: "post-ln",
  title: "Post-LN blocks",
  objective: "Compute a Post-LN block and compare its outputs with Pre-LN on the same weights.",
  blocks: [
    figure(FIG_POST_LN),
    figure(FIG_PRE_POST),
    {
      type: "paragraph",
      text: "The original Transformer normalises after each residual addition: h = LN₁(x + MHA(x)), y = LN₂(h + FFN(h)). Every block output therefore has mean 0 and variance ≈ 1 per token (before γ and β). It works well for 6- or 12-layer models, but deep Post-LN stacks are harder to train: the normalisation sits on the residual path and rescales gradients at every block.",
    },
    figure(FIG_STACK_SCALE),
    {
      type: "check",
      questions: [
        {
          question: "Which arrangement guarantees that every block output is normalised?",
          options: ["Post-LN", "Pre-LN", "Both", "Neither"],
          answer: 0,
          explanation: "Post-LN ends every block with a normalisation; Pre-LN outputs the raw residual stream.",
        },
      ],
    },
  ],
};

const SECTION_12: LessonSection = {
  id: "dropout",
  title: "Dropout, training and inference",
  objective: "Explain what dropout does in training and why it is switched off at inference.",
  blocks: [
    figure(FIG_DROPOUT),
    {
      type: "paragraph",
      text: "During training, the original Transformer applies dropout (p = 0.1) to each sub-layer's output before the residual addition, and to the embeddings. Dropout zeroes each value with probability p and divides the survivors by 1 − p (inverted dropout), so the expected value is unchanged. It discourages the network from relying on any single feature.",
    },
    {
      type: "paragraph",
      text: "At inference dropout is the identity: nothing is dropped and nothing is rescaled, so the same input always gives the same output. In PyTorch this is what model.eval() switches on. Everything in this module (lesson, lab and course) computes the inference path; training is explained, not run.",
    },
    {
      type: "check",
      questions: [
        {
          question: "What does inverted dropout with p = 0.5 do to a value it keeps, during training?",
          options: ["Multiplies it by 2", "Leaves it unchanged", "Halves it", "Sets it to 0"],
          answer: 0,
          explanation: "Survivors are divided by 1 − p = 0.5, so the expected value stays the same.",
        },
      ],
    },
  ],
};

const SECTION_13: LessonSection = {
  id: "stacking",
  title: "Stacking Transformer blocks",
  objective: "Describe how blocks are stacked and what the final normalisation is for.",
  blocks: [
    figure(FIG_STACK),
    {
      type: "paragraph",
      text: "A model applies N blocks one after another, each with its own weights: the base Transformer has 6 encoder blocks, GPT-2 small 12, LLaMA-7B 32. Block i reads block i − 1's output; the shape [n × d_model] is the same everywhere, so any number of blocks fits together. Pre-LN stacks add a final normalisation before the output head (GPT-2's ln_f, LLaMA's final RMSNorm).",
    },
    {
      type: "related",
      items: [
        { label: "Stack 1–6 blocks and inspect every stage", href: `${LAB}#block`, kind: "experiment" },
        { label: "Implement a stack", href: `${COURSE}#stacking`, kind: "implement" },
      ],
    },
    {
      type: "check",
      questions: [
        {
          question: "Why can any number of blocks be stacked?",
          options: ["Each block maps [n × d_model] to [n × d_model]", "Each block halves the width", "Blocks share their weights", "Attention removes the sequence length"],
          answer: 0,
          explanation: "Input and output shapes are identical, so blocks compose.",
        },
      ],
    },
  ],
};

const SECTION_14: LessonSection = {
  id: "cost",
  title: "Parameters, complexity and memory",
  objective: "Count a block's parameters and multiplications and say which part dominates.",
  blocks: [
    figure(FIG_PARAMS),
    {
      type: "table",
      caption: "Parameters in one block (computed by blockParameterCount)",
      columns: ["Model", "Attention", "FFN", "Norms", "Block total"],
      rows: MODEL_COUNTS.map((m) => [m.label, count(m.count.attention), count(m.count.ffn), count(m.count.norms), count(m.count.total)]),
    },
    {
      type: "paragraph",
      text: `A standard block has 4·d_model² attention weights and 2·d_model·d_ff FFN weights, plus biases and the normalisations' γ and β. With d_ff = 4·d_model the FFN holds about two thirds of the block: ${GPT2 ? count(GPT2.count.ffn) : ""} of GPT-2 small's ${GPT2 ? count(GPT2.count.total) : ""} per-block parameters (the base Transformer: ${BASE ? count(BASE.count.total) : ""}; a LLaMA-style 4096-wide block: ${LLAMA ? count(LLAMA.count.total) : ""}).`,
    },
    figure(FIG_COST),
    {
      type: "paragraph",
      text: "Time grows linearly with n in the FFN and projections and quadratically in attention's score and weighted-sum steps. Memory for parameters is fixed (bytes per value × parameters); activations grow with batch size and n. These are simplified counts of multiplications and stored numbers, not measured speed: real kernels fuse operations and real models use lower precision.",
    },
    {
      type: "related",
      items: [{ label: "Implement the cost formulas", href: `${COURSE}#cost`, kind: "implement" }],
    },
    {
      type: "check",
      questions: [
        {
          question: "With d_ff = 4·d_model and biases ignored, what fraction of a block's weights are in the FFN?",
          options: ["2/3 (8·d² of 12·d²)", "1/2", "1/4", "Almost none"],
          answer: 0,
          explanation: "Attention has 4·d², the FFN 2·d·4d = 8·d².",
        },
      ],
    },
  ],
};

const SECTIONS: readonly LessonSection[] = [SECTION_1, SECTION_2, SECTION_3, SECTION_4, SECTION_5, SECTION_6, SECTION_7, SECTION_8, SECTION_9, SECTION_10, SECTION_11, SECTION_12, SECTION_13, SECTION_14];

const CHAPTERS: readonly LessonChapter[] = [
  { title: "The block and its layers", sectionIds: ["block-architecture", "linear-layers", "feed-forward"] },
  { title: "Activations", sectionIds: ["relu", "gelu", "silu-swiglu"] },
  { title: "Residuals and normalisation", sectionIds: ["residual-connections", "layer-norm", "rms-norm", "pre-ln", "post-ln"] },
  { title: "Training, stacking and cost", sectionIds: ["dropout", "stacking", "cost"] },
];

export const transformerBlocksLesson: Lesson = {
  moduleId: "transformer-blocks",
  sections: SECTIONS,
  chapters: CHAPTERS,
  summary: [
    "A Transformer block has two sub-layers, multi-head attention and a feed-forward network, each with a residual connection and a normalisation. It maps [n × d_model] to [n × d_model].",
    "Attention mixes tokens; the FFN, the normalisations and the residual additions work on each token separately.",
    "The FFN expands to d_ff (usually 4·d_model), applies ReLU, GELU or SiLU, and projects back. SwiGLU gates one expansion with SiLU of another and uses three matrices.",
    `Exact GELU is x·Φ(x); the tanh formula approximates it to within ${GELU_GAP_MAX.toExponential(1)} on [−6, 6].`,
    "LayerNorm normalises each token over its own features with mean and variance; RMSNorm only divides by the root mean square.",
    "Pre-LN (h = x + MHA(LN(x))) keeps an unbroken residual stream and needs a final norm; Post-LN normalises after each addition.",
    "Dropout is active only in training; inference is deterministic.",
    "With d_ff = 4·d_model, about two thirds of a block's parameters are in the FFN; attention's n² terms dominate long sequences.",
  ],
};
