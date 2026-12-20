/** The Transformer Architectures Lab's explorers, in teaching order. The ID is the URL hash. */
export const TA_EXPLORERS = [
  { id: "families", label: "Architectures and tensor flow", summary: "Encoder-only, decoder-only and encoder–decoder side by side, with the real shape of every stage." },
  { id: "masks", label: "Bidirectional versus causal", summary: "Edit a sequence and switch masks: bidirectional, causal, prefix-LM and sliding window." },
  { id: "cross", label: "Cross-attention", summary: "Queries from the decoder, keys and values from the encoder, with any source and target lengths." },
  { id: "encoder", label: "Encoder-only forward pass", summary: "A BERT-style encoder on your tokens: every block, every head, padding included." },
  { id: "decoder", label: "Decoder-only forward pass", summary: "A GPT-style decoder: causal blocks, final norm and next-token probabilities." },
  { id: "enc-dec", label: "Encoder–decoder forward pass", summary: "Encode a source, decode a target with cross-attention, read the logits." },
] as const;

export function taExplorerForHash(hash: string): (typeof TA_EXPLORERS)[number] {
  return TA_EXPLORERS.find((e) => e.id === hash) ?? TA_EXPLORERS[0];
}
