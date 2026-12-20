/**
 * Parameter counts of whole models by architecture family, built on blockParameterCount (Module 06).
 * Simplified: learned positions, segment embeddings and task heads beyond the LM head are not counted.
 */
import { multiHeadParameterCount } from "../attention/multi-head-cost";
import { blockParameterCount, type BlockConfig } from "../transformer/cost";
import { AttentionError } from "../attention/errors";

export type ArchitectureKind = "encoder-only" | "decoder-only" | "encoder-decoder";

// #region architecture-parameter-count
export interface ArchitectureConfig extends BlockConfig {
  vocabSize: number;
  encoderLayers: number;
  decoderLayers: number;
  /** LM head shares the embedding matrix (GPT-2, T5); otherwise it adds V · d_model. */
  tiedEmbeddings: boolean;
}

/** Embeddings + blocks (+ cross-attention for encoder-decoder decoders) + final norms (+ untied head). */
export function architectureParameterCount(kind: ArchitectureKind, config: ArchitectureConfig) {
  if (!Number.isSafeInteger(config.vocabSize) || config.vocabSize < 1) throw new AttentionError("invalid-dimension", "The vocabulary needs at least one token.");
  const d = config.dModel;
  const block = blockParameterCount(config).total;
  const norm = config.norm === "layer" ? 2 * d : d;
  const cross = multiHeadParameterCount({ dModel: d, heads: config.heads }, { bias: config.bias !== false }).total + norm; // + its norm
  const embeddings = config.vocabSize * d;
  const head = config.tiedEmbeddings ? 0 : config.vocabSize * d;
  const encoder = kind === "decoder-only" ? 0 : config.encoderLayers * block + norm;
  const decoder = kind === "encoder-only" ? 0 : config.decoderLayers * (block + (kind === "encoder-decoder" ? cross : 0)) + norm;
  const total = embeddings + encoder + decoder + head;
  if (!Number.isSafeInteger(total)) throw new AttentionError("too-large", "These sizes give a count too large to represent exactly.");
  return { embeddings, encoder, decoder, head, total };
}
// #endregion
