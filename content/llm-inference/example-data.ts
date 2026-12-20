/**
 * The worked example of Module 08: the SYNTHETIC decoder-only model of Module 07 (seeded weights,
 * never trained) continuing the prompt “<bos> the cat”. Its next-token distributions are real
 * outputs of lib/architectures, but they carry no linguistic meaning; the module studies how a
 * token is chosen from them. <pad> and <bos> are suppressed during generation, as real decoders
 * suppress special tokens.
 */
import { decoderOnlyForward } from "../../lib/architectures/architectures";
import type { DecodingOptions } from "../../lib/inference/sampling";
import { BOS, EOS, MODEL, PAD, VOCABULARY, ids } from "../transformer-architectures/model-data";

export { BOS, EOS, MODEL, PAD, VOCABULARY, ids };
export const VOCAB: readonly string[] = VOCABULARY;
export const PROMPT_WORDS = ["<bos>", "the", "cat"] as const;
export const PROMPT = ids(PROMPT_WORDS);
export const SUPPRESS: readonly number[] = [PAD, BOS];

/** The model's logits for the token after “<bos> the cat”. */
export const NEXT_LOGITS: readonly number[] = decoderOnlyForward(PROMPT, MODEL).logits[PROMPT.length - 1] ?? [];

/** Decoding options with the special tokens suppressed. */
export const decoding = (strategy: DecodingOptions["strategy"], repetitionPenalty = 1): DecodingOptions => ({ strategy, repetitionPenalty, suppressTokens: SUPPRESS });
export const words = (tokens: readonly number[]) => tokens.map((t) => VOCAB[t] ?? "?");

/** GPT-2 small, for cost figures (Radford et al., 2019). */
export const GPT2_COST = { dModel: 768, dFf: 3072, layers: 12, vocabSize: 50257 } as const;
