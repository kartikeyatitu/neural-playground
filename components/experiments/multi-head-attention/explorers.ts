/** The Multi-Head Attention Lab's explorers, in teaching order. The ID is the URL hash: /learn/multi-head-attention/experiment#heads. */
export const MULTI_HEAD_EXPLORERS = [
  { id: "shapes", label: "Configuration and shapes", summary: "Choose n, d_model, h, d_k and d_v; see every tensor's shape, the parameters, the multiplications and the memory." },
  { id: "projections", label: "Projections and splitting", summary: "Edit X and the packed weights; see one packed product cut into heads, and the same heads computed separately." },
  { id: "head", label: "One head, step by step", summary: "Pick a head and a query; step through scores, scaling, masking, softmax and the weighted values." },
  { id: "compare", label: "Comparing heads", summary: "Every head's weights side by side: heatmaps, connections, entropy and differences." },
  { id: "output", label: "Concatenation and Wᴼ", summary: "Join the head outputs, mix them with an editable Wᴼ and bias, and see each head's share of every output feature." },
  { id: "pipeline", label: "Complete layer", summary: "Embeddings, heads, weights, masks, positions and Wᴼ together, with every intermediate tensor." },
] as const;

export type MultiHeadExplorerId = (typeof MULTI_HEAD_EXPLORERS)[number]["id"];

/** The explorer a URL hash selects; the first one for an empty or unknown hash. */
export function explorerForHash(hash: string): (typeof MULTI_HEAD_EXPLORERS)[number] {
  return MULTI_HEAD_EXPLORERS.find((explorer) => explorer.id === hash) ?? MULTI_HEAD_EXPLORERS[0];
}
