/** The LLM Inference Lab's explorers, in teaching order. The ID is the URL hash. */
export const LI_EXPLORERS = [
  { id: "softmax", label: "Logits, softmax and temperature", summary: "Edit logits, watch the stable softmax step by step, and reshape the distribution with a temperature." },
  { id: "strategies", label: "Greedy versus sampling", summary: "The same prompt decoded greedily and by seeded sampling; change the seed, temperature and top-p." },
  { id: "filters", label: "Top-k and top-p", summary: "Filter the model's next-token distribution, see what is kept and renormalised, and draw a token." },
  { id: "penalty", label: "Repetition penalty", summary: "Mark tokens as already seen, choose a penalty, and compare logits, probabilities and a greedy run." },
  { id: "loop", label: "The generation loop", summary: "Step through generation token by token, with EOS, a token budget, and every intermediate of each choice." },
  { id: "cache", label: "KV cache", summary: "Watch keys accumulate in the cache, the new query attend to every position, and cached logits match a full recompute." },
  { id: "performance", label: "Cost, memory and latency", summary: "Estimate KV-cache memory, multiplications with and without a cache, and TTFT, TPOT and throughput for real model sizes." },
] as const;

export function liExplorerForHash(hash: string): (typeof LI_EXPLORERS)[number] {
  return LI_EXPLORERS.find((e) => e.id === hash) ?? LI_EXPLORERS[0];
}
