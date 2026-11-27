/**
 * Single source of truth for the learning path.
 * The sidebar, the dashboard progress total and the module cards all read from here.
 */

export type ModuleId =
  | "tokenization"
  | "embeddings"
  | "positional-encoding"
  | "self-attention"
  | "multi-head-attention"
  | "transformer-blocks"
  | "transformer-architectures"
  | "llm-inference";

export type ModuleStatus = "available" | "upcoming";

export interface LearningModule {
  id: ModuleId;
  order: number;
  title: string;
  status: ModuleStatus;
  /** Present only for modules highlighted on the dashboard. */
  featured?: {
    title: string;
    description: string;
  };
}

export const learningModules: readonly LearningModule[] = [
  {
    id: "tokenization",
    order: 1,
    title: "Tokenization",
    status: "upcoming",
    featured: { title: "Tokenization", description: "Text to tokens" },
  },
  {
    id: "embeddings",
    order: 2,
    title: "Embeddings",
    status: "upcoming",
    featured: { title: "Embeddings", description: "Vectors and meaning" },
  },
  {
    id: "positional-encoding",
    order: 3,
    title: "Positional Encoding",
    status: "upcoming",
  },
  {
    id: "self-attention",
    order: 4,
    title: "Self-Attention",
    status: "upcoming",
    featured: { title: "Self-Attention", description: "Q, K and V" },
  },
  {
    id: "multi-head-attention",
    order: 5,
    title: "Multi-Head Attention",
    status: "upcoming",
  },
  {
    id: "transformer-blocks",
    order: 6,
    title: "Transformer Blocks",
    status: "upcoming",
  },
  {
    id: "transformer-architectures",
    order: 7,
    title: "Transformer Architectures",
    status: "upcoming",
    featured: { title: "Transformer Architecture", description: "Model architecture" },
  },
  {
    id: "llm-inference",
    order: 8,
    title: "LLM Inference",
    status: "upcoming",
  },
];
