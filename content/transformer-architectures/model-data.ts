/**
 * The educational model of Modules 07 and 08: a 12-token vocabulary, d_model = 8, two heads of
 * width 4, d_ff = 16, two layers per stack, Pre-LN with LayerNorm. Every weight is SYNTHETIC: drawn
 * from {−1, −½, 0, ½, 1} by a fixed seed and scaled, never trained. The model's outputs therefore
 * carry no linguistic meaning; they exist so every step of a real forward pass can be inspected.
 */
import type { MultiHeadWeights } from "../../lib/attention/multi-head";
import type { ArchitectureModel, DecoderLayerParams } from "../../lib/architectures/architectures";
import type { Arrangement, TransformerBlockParams } from "../../lib/transformer/block";
import { syntheticMatrix } from "../experiments/multi-head-attention/presets";

export const VOCABULARY = ["<pad>", "<bos>", "<eos>", "the", "cat", "dog", "sat", "ran", "on", "mat", "a", "."] as const;
export const PAD = 0;
export const BOS = 1;
export const EOS = 2;
export const D_MODEL = 8;
export const HEADS = 2;
export const D_FF = 16;
export const LAYERS = 2;
export const CONFIG = { dModel: D_MODEL, heads: HEADS } as const;

const scaled = (m: number[][], f: number) => m.map((row) => row.map((v) => v * f));
const attention = (seed: number): MultiHeadWeights => ({
  wq: scaled(syntheticMatrix(D_MODEL, D_MODEL, seed), 0.5),
  wk: scaled(syntheticMatrix(D_MODEL, D_MODEL, seed + 1), 0.5),
  wv: scaled(syntheticMatrix(D_MODEL, D_MODEL, seed + 2), 0.5),
  wo: scaled(syntheticMatrix(D_MODEL, D_MODEL, seed + 3), 0.25),
});
const block = (seed: number): TransformerBlockParams => ({
  attention: { weights: attention(seed), config: CONFIG },
  norm1: { kind: "layer" },
  ffn: { kind: "standard", activation: "gelu", weights: { w1: scaled(syntheticMatrix(D_MODEL, D_FF, seed + 4), 0.5), w2: scaled(syntheticMatrix(D_FF, D_MODEL, seed + 5), 0.25) } },
  norm2: { kind: "layer" },
});
const decoderLayerParams = (seed: number): DecoderLayerParams => {
  const b = block(seed);
  return { selfAttention: b.attention, crossAttention: { weights: attention(seed + 50), config: CONFIG }, ffn: b.ffn, norm1: { kind: "layer" }, norm2: { kind: "layer" }, norm3: { kind: "layer" } };
};

/** The embedding table [12, 8]; the LM head is tied to it (logits = h · Eᵀ), as in GPT-2 and T5. */
export const EMBEDDINGS = { table: syntheticMatrix(VOCABULARY.length, D_MODEL, 701) };

export function buildModel(arrangement: Arrangement = "pre"): ArchitectureModel {
  return {
    embeddings: EMBEDDINGS,
    encoder: [block(100), block(110)],
    decoderOnly: [block(200), block(210)],
    decoder: [decoderLayerParams(300), decoderLayerParams(310)],
    finalNorm: { kind: "layer" },
    arrangement,
  };
}

export const MODEL = buildModel("pre");

/** Token text → ids, and back. Unknown words are not allowed (the vocabulary is closed). */
export const ids = (words: readonly string[]): number[] => words.map((w) => VOCABULARY.indexOf(w as (typeof VOCABULARY)[number]));
export const words = (tokenIds: readonly number[]): string[] => tokenIds.map((id) => VOCABULARY[id] ?? "?");

export const EXAMPLE_SOURCE = ["the", "cat", "sat", "on", "the", "mat", "<pad>"] as const;
export const EXAMPLE_SOURCE_REAL = EXAMPLE_SOURCE.map((w) => w !== "<pad>");
export const EXAMPLE_TARGET = ["<bos>", "a", "cat", "sat"] as const;
