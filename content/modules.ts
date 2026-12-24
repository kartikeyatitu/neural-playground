/**
 * Single source of truth for the learning path.
 * The sidebar, the dashboard, the /learn hub and every module page read from here.
 * Lookup and navigation helpers live in ./module-registry.ts.
 */
import { PROMPT_STUDIO_WORKSPACE, type CurriculumWorkspace } from "./workspaces";

/**
 * Curriculum groups (phases) in order. A group holds built modules (ModuleIds, with routes) and
 * upcoming topics (plain titles, no routes), so an unbuilt topic can never be linked to. A group
 * can also hold workspaces: shared tools such as the Prompt Studio, which are linked from the group
 * but are not modules, are not numbered and have no Learn / Experiment / Implement pages.
 */
export const CURRICULUM_GROUP_IDS = ["llm-fundamentals", "prompt-engineering", "rag-retrieval", "agentic-ai-mcp", "practical-ai-projects"] as const;

export type CurriculumGroupId = (typeof CURRICULUM_GROUP_IDS)[number];

export interface CurriculumGroupDetails {
  title: string;
  /** One sentence shown on the hub and the dashboard. */
  summary: string;
  /** Planned topics, in order, that are not built yet. Never links: they have no routes. */
  upcoming: readonly string[];
  /** Unnumbered workspaces listed above the group's modules. Each href must be a built route. */
  workspaces: readonly CurriculumWorkspace[];
}


export const CURRICULUM_GROUPS: Record<CurriculumGroupId, CurriculumGroupDetails> = {
  "llm-fundamentals": {
    title: "LLM Fundamentals",
    summary: "How a language model turns text into tokens, vectors, attention and generated text.",
    upcoming: [],
    workspaces: [],
  },
  "prompt-engineering": {
    title: "Prompt Engineering",
    summary: "How to instruct a model reliably, and where instructions stop and application code must take over.",
    upcoming: [
      "Context Engineering",
      "Model Parameters",
      "Structured Outputs",
      "Prompt Templates",
      "Prompt Chaining",
      "Model Comparison",
      "Evaluations",
      "Prompt Versioning and Optimization",
      "Security and Reliability",
    ],
    workspaces: [PROMPT_STUDIO_WORKSPACE],
  },
  "rag-retrieval": {
    title: "RAG and Retrieval",
    summary: "Grounding a model's answers in your own documents.",
    upcoming: ["Document Processing", "Chunking", "Embeddings and Vector Databases", "Semantic Search", "Hybrid Retrieval", "Reranking", "RAG Pipelines", "Graph RAG"],
    workspaces: [],
  },
  "agentic-ai-mcp": {
    title: "Agentic AI and MCP",
    summary: "Models that call tools, run in loops and coordinate with people and other agents.",
    upcoming: ["Tool Calling", "Agent Execution Loops", "Workflow Orchestration", "MCP", "Multi-Agent Systems", "Agent Memory", "Human-in-the-Loop Workflows"],
    workspaces: [],
  },
  "practical-ai-projects": {
    title: "Practical AI Projects",
    summary: "End-to-end applications that combine everything above.",
    upcoming: ["Resume Parser", "Support Ticket Classifier", "AI SQL Generator", "AI Schema Mapper", "OpenAPI Specification Generator", "AI Code Reviewer"],
    workspaces: [],
  },
};

/**
 * Module IDs in learning-path order, grouped by curriculum group (a test checks that each group's
 * modules are consecutive and in group order). Also used as the URL segment: /learn/<id>.
 */
export const MODULE_IDS = [
  "tokenization",
  "embeddings",
  "positional-encoding",
  "self-attention",
  "multi-head-attention",
  "transformer-blocks",
  "transformer-architectures",
  "llm-inference",
  "prompt-fundamentals",
  "messages-and-roles",
  "prompting-techniques",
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
  group: CurriculumGroupId;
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
  /** 1-based position in the whole learning path, derived from MODULE_IDS. Orders prerequisites and the pager. */
  order: number;
  /** 1-based position within its curriculum group: the number shown to learners ("Module 01"). */
  groupOrder: number;
}

// A Record keyed by ModuleId: the compiler rejects a missing or unknown module.
const MODULE_DETAILS: Record<ModuleId, ModuleDetails> = {
  tokenization: {
    group: "llm-fundamentals",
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
    group: "llm-fundamentals",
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
    group: "llm-fundamentals",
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
    group: "llm-fundamentals",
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
    group: "llm-fundamentals",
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
    group: "llm-fundamentals",
    title: "Transformer Blocks",
    summary: "The repeating unit that stacks into a full model.",
    introduction:
      "A Transformer is a stack of identical-shape blocks. Each block combines multi-head attention with a position-wise feed-forward network, wrapped in residual connections and normalisation. This module builds a block from its parts (linear layers, ReLU, GELU, SiLU and SwiGLU, residuals, LayerNorm and RMSNorm), compares Pre-LN with Post-LN on real numbers, and stacks blocks.",
    objectives: [
      "Identify the components of a Transformer block, their order and their shapes.",
      "Compute a feed-forward network with ReLU, GELU or SiLU, and a SwiGLU network.",
      "Normalise token rows with LayerNorm and RMSNorm, and explain why the statistics are per token.",
      "Compare Pre-LN and Post-LN blocks and explain why residual connections help deep stacks.",
      "Count a block's parameters and multiplications and see where they go.",
    ],
    prerequisites: ["multi-head-attention"],
    availability: { learn: "lesson", experiment: true, implement: true },
  },
  "transformer-architectures": {
    group: "llm-fundamentals",
    title: "Transformer Architectures",
    summary: "Encoder-only, decoder-only and encoder–decoder models compared.",
    introduction:
      "The same blocks can be arranged in different ways. Encoder-only models such as BERT read the whole input at once, decoder-only models such as GPT and LLaMA generate text left to right, and encoder–decoder models such as the original Transformer and T5 map one sequence to another through cross-attention. This module runs all three on a small synthetic model and compares their masks, objectives and sizes.",
    objectives: [
      "Distinguish encoder-only, decoder-only and encoder–decoder architectures and their data flow.",
      "Apply bidirectional, causal and cross-attention masks, including padding and different source and target lengths.",
      "Compute cross-attention with queries from the decoder and keys and values from the encoder.",
      "Explain masked language modelling, next-token prediction, conditional generation and teacher forcing.",
      "Match each family to tasks, and count a model's parameters by component.",
    ],
    prerequisites: ["transformer-blocks"],
    availability: { learn: "lesson", experiment: true, implement: true },
    featured: true,
  },
  "llm-inference": {
    group: "llm-fundamentals",
    title: "LLM Inference",
    summary: "How a trained model turns probabilities into generated text.",
    introduction:
      "At inference time a model repeatedly predicts a probability distribution over the next token, picks one, appends it and repeats. How that token is chosen shapes the output. This module turns logits into probabilities, compares greedy decoding with temperature, top-k, top-p and seeded sampling, adds a repetition penalty and stopping rules, and builds a key–value cache that makes each step process one token — while still attending over the whole context. It ends with memory, compute and latency estimates.",
    objectives: [
      "Convert logits into a next-token distribution with a numerically stable softmax.",
      "Compare greedy decoding with temperature, top-k, top-p and seeded sampling, and apply a repetition penalty.",
      "Implement the autoregressive loop with end-of-sequence, token-budget and context-length stops.",
      "Explain what a key–value cache stores and saves, and why attention over the growing context remains.",
      "Estimate KV-cache memory and per-step compute, and define time to first token, time per output token and throughput.",
    ],
    prerequisites: ["tokenization", "transformer-architectures"],
    availability: { learn: "lesson", experiment: true, implement: true },
  },
  "prompt-fundamentals": {
    group: "prompt-engineering",
    title: "Prompt Fundamentals",
    summary: "What a prompt is made of, and how each part changes what a model is asked to do.",
    introduction:
      "A prompt is the text a model conditions on before it generates. This module takes one prompt apart (role, task, context, constraints, examples and output format), shows how it travels through the tokenizer and the Transformer from the first eight modules, and separates what a prompt can request from what only application code can guarantee. It ends with ablation: removing one component at a time, under controlled conditions, to learn what each one contributes.",
    objectives: [
      "Explain what a prompt is and how it reaches the model as tokens, embeddings and attention.",
      "Identify a prompt's role, task, context, constraints, examples and output format, and what each contributes.",
      "Write a zero-shot prompt and say when examples would help.",
      "Distinguish prompt engineering from context engineering, and instructions from programmatic guarantees.",
      "Design a prompt ablation as a controlled experiment, and recognise uncontrolled ones.",
    ],
    prerequisites: ["llm-inference"],
    availability: { learn: "lesson", experiment: true, implement: true },
  },
  "messages-and-roles": {
    group: "prompt-engineering",
    title: "Messages and Roles",
    summary: "How chat models receive structured conversations instead of one string.",
    introduction:
      "Chat APIs accept a list of messages, each with a role such as system, user, assistant or tool, rather than one block of text. This module explains what each role is for, why every request to a stateless API resends the conversation, how server-managed conversation state differs, and why an instruction's priority says nothing about whether a message's content is true. It uses one short SQL conversation throughout.",
    objectives: [
      "Compare a single-string prompt with a structured list of messages.",
      "Describe system, developer, user, assistant and tool messages, and how providers differ.",
      "Explain why a stateless request must resend history, and what that costs in context.",
      "Distinguish instruction priority from factual trust, and an assistant's acknowledgement from an enforced policy.",
      "Build, reorder, validate and serialise a conversation in TypeScript.",
    ],
    prerequisites: ["prompt-fundamentals"],
    availability: { learn: "lesson", experiment: true, implement: true },
  },
  "prompting-techniques": {
    group: "prompt-engineering",
    title: "Prompting Techniques",
    summary: "Examples, roles, delimiters, decomposition and verification: what each technique changes, and how to compare them.",
    introduction:
      "A prompt can show the model examples, assign it a persona, separate instructions from untrusted documents, break a task into steps, or pair it with a check that catches bad output. This module builds each technique from the prompt components of Module 01 and the messages of Module 02, explains it in terms of tokens, attention and the context window, and is explicit about its limits: none of them changes the model's weights, more examples are not always better, and only application code can guarantee anything.",
    objectives: [
      "Write zero-, one- and few-shot prompts, and choose, order and diversify demonstrations.",
      "Distinguish in-context learning from fine-tuning, and a persona from an API message role.",
      "Use contrastive examples and delimiters, and explain why delimiters are not a security boundary.",
      "Decompose a task into steps in one call or several, and introduce prompt chaining.",
      "Pair generation with deterministic verification and a bounded retry, and compare techniques with controlled evaluations.",
    ],
    prerequisites: ["messages-and-roles"],
    availability: { learn: "lesson", experiment: true, implement: true },
  },
};

/** All modules in learning-path order. */
export const learningModules: readonly LearningModule[] = MODULE_IDS.map((id, index) => ({
  id,
  order: index + 1,
  groupOrder: MODULE_IDS.slice(0, index + 1).filter((other) => MODULE_DETAILS[other].group === MODULE_DETAILS[id].group).length,
  ...MODULE_DETAILS[id],
}));
