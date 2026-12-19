/** The Self-Attention Lab's explorers, in teaching order. The ID is the URL hash: /learn/self-attention/experiment#masks. */
export const EXPLORERS = [
  { id: "projections", label: "Q/K/V projections", summary: "Edit X and the three weight matrices; see Q = XWq, K = XWk and V = XWv with every shape." },
  { id: "scores", label: "Attention scores", summary: "Compare every query with every key: S = QKᵀ, one cell at a time." },
  { id: "softmax", label: "Scaling and softmax", summary: "Scale the scores, subtract the maximum, exponentiate and normalize each row." },
  { id: "heatmap", label: "Heatmap and output", summary: "Pick a query, edit the values, and see each weighted contribution add up to the output." },
  { id: "masks", label: "Causal and padding masks", summary: "Block future keys, padding keys or both, and see what softmax does with the rest." },
  { id: "pipeline", label: "Complete pipeline", summary: "X → position → Q/K/V → scores → scale → mask → softmax → A·V, with every matrix." },
] as const;

export type ExplorerId = (typeof EXPLORERS)[number]["id"];

/** The explorer a URL hash selects; the first one for an empty or unknown hash. */
export function explorerForHash(hash: string): (typeof EXPLORERS)[number] {
  return EXPLORERS.find((explorer) => explorer.id === hash) ?? EXPLORERS[0];
}
