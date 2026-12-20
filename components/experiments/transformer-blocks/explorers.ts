/** The Transformer Blocks Lab's explorers, in teaching order. The ID is the URL hash. */
export const TB_EXPLORERS = [
  { id: "activations", label: "Activation functions", summary: "Type inputs and compare ReLU, exact GELU, GELU's tanh approximation and SiLU." },
  { id: "ffn", label: "FFN and SwiGLU", summary: "Expand to d_ff, apply a nonlinearity or a gate, and project back to d_model." },
  { id: "residual", label: "Residual connections", summary: "Add a sub-layer's update to its input and see what the stream keeps." },
  { id: "norms", label: "LayerNorm and RMSNorm", summary: "Means, variances, RMS, ε, γ and β for one token row." },
  { id: "pre-post", label: "Pre-LN versus Post-LN", summary: "The same weights in both arrangements, with every intermediate value." },
  { id: "block", label: "Complete block stack", summary: "Configure inputs, attention, normalisation, FFN and 1–6 blocks; inspect any stage." },
] as const;

export function tbExplorerForHash(hash: string): (typeof TB_EXPLORERS)[number] {
  return TB_EXPLORERS.find((explorer) => explorer.id === hash) ?? TB_EXPLORERS[0];
}
