/**
 * Single source of truth for the learning path.
 * The sidebar, the dashboard, the /learn hub and every module page read from here.
 * Lookup and navigation helpers live in ./module-registry.ts.
 */

/** Module IDs in learning-path order. Also used as the URL segment: /learn/<id>. */
export const MODULE_IDS = [
  "tokenization",
  "embeddings",
  "positional-encoding",
  "self-attention",
  "multi-head-attention",
  "transformer-blocks",
  "transformer-architectures",
  "llm-inference",
] as const;

export type ModuleId = (typeof MODULE_IDS)[number];

/**
 * What each experience of a module currently offers. Read through getExperienceStatus()
 * in ./module-registry.ts; tests check it against the lesson registry.
 * - learn: "lesson" = a full written lesson; "overview" = introduction and objectives only.
 * - experiment / implement: true once the interactive lab or the implementation lab exists.
 */
export interface ModuleAvailability {
  learn: "lesson" | "overview";
  experiment: boolean;
  implement: boolean;
}

interface ModuleDetails {
  title: string;
  /** One sentence: the module's short description, used on every card and as the page description. */
  summary: string;
  /** Short paragraph opening the module overview. */
  introduction: string;
  /** What a learner should be able to do after the module. */
  objectives: readonly string[];
  /** Earlier modules a learner should finish first, in path order. Empty for the first module. */
  prerequisites: readonly ModuleId[];
  availability: ModuleAvailability;
  /** Highlighted on the dashboard. Cards show the module's own title and summary. */
  featured?: true;
}

export interface LearningModule extends ModuleDetails {
  id: ModuleId;
  /** 1-based position in the learning path, derived from MODULE_IDS. */
  order: number;
}

// A Record keyed by ModuleId: the compiler rejects a missing or unknown module.
const MODULE_DETAILS: Record<ModuleId, ModuleDetails> = {
  tokenization: {
    title: "Tokenization",
    summary: "How raw text becomes the integer sequences a model actually reads.",
    introduction:
      "Language models don't work with characters or words directly. A tokenizer splits text into tokens from a fixed vocabulary and maps each one to an integer ID, which the model's embedding layer then turns into a vector. This module explains why most modern models use subword tokenization, and how Byte Pair Encoding, one common subword method, builds a vocabulary by repeatedly merging the most frequent adjacent pair of symbols.",
    objectives: [
      "Explain why text is converted to token IDs, and how the embedding layer turns those IDs into vectors.",
      "Distinguish text, tokens and token IDs, and describe how a vocabulary maps between them.",
      "Compare character-, word- and subword-level tokenization and their trade-offs.",
      "Describe what common special tokens are for.",
      "Explain how Byte Pair Encoding learns merge rules and applies them to encode new words.",
    ],
    prerequisites: [],
    availability: { learn: "lesson", experiment: true, implement: true },
    featured: true,
  },
  embeddings: {
    title: "Embeddings",
    summary: "How token IDs become vectors that capture meaning.",
    introduction:
      "A token ID is only an index. An embedding layer turns each ID into a learned vector, so tokens used in similar contexts tend to end up close together. This module covers embedding tables and lookup, how embeddings are learned, vector similarity, and what the geometry of an embedding space can and cannot tell you.",
    objectives: [
      "Explain why token IDs are categorical labels and why a model needs vectors instead.",
      "Describe the embedding matrix and perform an embedding lookup by hand.",
      "Trace how a gradient step updates the embedding rows used in a batch.",
      "Compute dot products and cosine similarities, and interpret them with care.",
      "Explain how token embeddings and positional information form the Transformer's input.",
      "Distinguish static token embeddings from contextual hidden states.",
    ],
    prerequisites: ["tokenization"],
    availability: { learn: "lesson", experiment: true, implement: true },
    featured: true,
  },
  "positional-encoding": {
    title: "Positional Encoding",
    summary: "How a Transformer knows the order of its tokens.",
    introduction:
      "Token embeddings say which token is which, but not where it sits, and self-attention on its own ignores order, so without extra information “dog bites man” and “man bites dog” look the same. This module covers the three most widely documented ways of adding order: learned position embeddings and fixed sinusoidal encodings, both added to the input, and Rotary Position Embedding (RoPE), which rotates queries and keys so that attention scores depend on relative position.",
    objectives: [
      "Explain why self-attention without positional information cannot tell different token orders apart.",
      "Construct sinusoidal positional encodings and relate each dimension's frequency to its wavelength.",
      "Describe learned position embeddings and the length limit of a learned table.",
      "Apply RoPE's pairwise rotations to queries and keys, and show why the attention score depends on relative position.",
      "Compare learned, sinusoidal and rotary methods: where each acts, what is learned, and how each handles sequence length.",
    ],
    prerequisites: ["embeddings"],
    availability: { learn: "lesson", experiment: true, implement: true },
  },
  "self-attention": {
    title: "Self-Attention",
    summary: "How each token gathers information from every other token.",
    introduction:
      "Self-attention lets every token build a new representation from the whole sequence. Each token's vector is projected into a query, a key and a value by learned matrices; every query is compared with every key, the scores are scaled, masked where needed and turned into weights by softmax, and those weights mix the values into one output per token. This module works through scaled dot-product attention one matrix at a time, with every shape and number shown, then adds causal and padding masks, positional information and the cost of attention on long sequences.",
    objectives: [
      "Explain why a token needs information from other tokens, and what self-attention computes.",
      "Derive queries, keys and values as separate learned projections of the input, with their shapes.",
      "Compute attention scores with QKᵀ and explain the scaling by √dₖ.",
      "Apply a numerically stable softmax over each query's scores and read the resulting attention weights.",
      "Calculate each output as a weighted sum of value vectors.",
      "Apply causal and padding masks before softmax, and handle a fully masked row.",
      "Explain how additive positions and RoPE give attention information about order.",
      "Estimate how the cost of attention grows with sequence length.",
    ],
    prerequisites: ["embeddings", "positional-encoding"],
    availability: { learn: "lesson", experiment: true, implement: true },
    featured: true,
  },
  "multi-head-attention": {
    title: "Multi-Head Attention",
    summary: "Why Transformers run several attention operations in parallel.",
    introduction:
      "A single attention head gives every token one attention distribution. Multi-head attention runs several smaller heads side by side, each with its own learned projections, then concatenates their outputs and mixes them with an output projection. This module traces every step on a small worked example and shows what the heads' different patterns can and cannot tell you.",
    objectives: [
      "Explain why one softmax per query limits a single head, and what h parallel heads add.",
      "Compute dₖ and dᵥ from d_model and h, and trace every tensor shape through the layer.",
      "Split packed projections into heads, run attention per head, concatenate and project with Wᴼ.",
      "Apply masks and positions correctly in every head, and count parameters and cost.",
      "Place multi-head attention in a Transformer block and compare it with MQA and GQA.",
    ],
    prerequisites: ["self-attention"],
    availability: { learn: "lesson", experiment: true, implement: true },
  },
  "transformer-blocks": {
    title: "Transformer Blocks",
    summary: "The repeating unit that stacks into a full model.",
    introduction:
      "A Transformer is a stack of identical blocks. Each block combines attention with a position-wise feed-forward network, wrapped in residual connections and layer normalisation. This module assembles a block from its parts and explains what each part contributes to stable training of deep models.",
    objectives: [
      "Identify the components of a Transformer block and their order.",
      "Explain the role of residual connections in deep networks.",
      "Describe layer normalisation and the difference between pre-norm and post-norm blocks.",
      "Describe the feed-forward network applied independently at each position.",
    ],
    prerequisites: ["multi-head-attention"],
    availability: { learn: "overview", experiment: false, implement: false },
  },
  "transformer-architectures": {
    title: "Transformer Architectures",
    summary: "Encoder-only, decoder-only and encoder–decoder models compared.",
    introduction:
      "The same building blocks can be arranged in different ways. Encoder-only models such as BERT read the whole input at once, decoder-only models such as GPT generate text left to right, and encoder–decoder models such as T5 map one sequence to another. This module compares these families and the tasks each one suits.",
    objectives: [
      "Distinguish encoder-only, decoder-only and encoder–decoder architectures.",
      "Explain how masking differs between bidirectional and causal models.",
      "Match each architecture to the tasks it is typically used for.",
      "Estimate how a model's parameter count grows with its dimensions.",
    ],
    prerequisites: ["transformer-blocks"],
    availability: { learn: "overview", experiment: false, implement: false },
    featured: true,
  },
  "llm-inference": {
    title: "LLM Inference",
    summary: "How a trained model turns probabilities into generated text.",
    introduction:
      "At inference time a model repeatedly predicts a probability distribution over the next token, picks one, appends it and repeats. How that token is chosen shapes the output. This module covers logits, softmax, greedy decoding, temperature, top-k and top-p sampling, and why caching keys and values makes generation faster.",
    objectives: [
      "Convert logits into a next-token probability distribution.",
      "Compare greedy decoding with temperature, top-k and top-p sampling.",
      "Describe the autoregressive generation loop.",
      "Explain how a key–value cache avoids recomputing attention.",
    ],
    prerequisites: ["tokenization", "transformer-architectures"],
    availability: { learn: "overview", experiment: false, implement: false },
  },
};

/** All modules in learning-path order. */
export const learningModules: readonly LearningModule[] = MODULE_IDS.map((id, index) => ({
  id,
  order: index + 1,
  ...MODULE_DETAILS[id],
}));
