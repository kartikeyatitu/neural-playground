/** The Positional Encoding Lab's explorers, in teaching order. The ID is the URL hash: /learn/positional-encoding/experiment#rope. */
export const EXPLORERS = [
  { id: "order", label: "Sequence order", summary: "Why attention needs position: the same tokens in two orders, with and without position vectors." },
  { id: "sinusoidal", label: "Sinusoidal matrix", summary: "The full sinusoidal encoding table, and the working behind any single value." },
  { id: "frequencies", label: "Frequencies", summary: "Each dimension's frequency and wavelength, and its wave across positions." },
  { id: "learned", label: "Learned table", summary: "A small learned position table: lookup, addition, and its length limit." },
  { id: "rope", label: "RoPE", summary: "Rotate a query and a key by their positions and watch the score depend only on the offset." },
  { id: "compare", label: "Compare methods", summary: "Learned, sinusoidal and RoPE side by side on the same two tokens." },
] as const;
