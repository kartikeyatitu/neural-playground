/**
 * The autoregressive generation loop on the decoder-only model of Module 07: predict a
 * distribution for the next token, choose one (sampling.ts), append it, repeat — until the
 * end-of-sequence token is chosen, `maxNewTokens` have been generated, or the context is full.
 * With `cache: true` the prompt is prefilled once and each later step processes one token against
 * the KV cache; with `cache: false` every step re-runs the whole sequence. Both give the same
 * tokens (the logits agree within rounding).
 */
import { AttentionError } from "../attention/errors";
import { decoderOnlyForward, type ArchitectureModel } from "../architectures/architectures";
import { seededRandom } from "../transformer/random";
import { cacheLength, decodeStep, prefill, type KvCache } from "./kv-cache";
import { chooseNextToken, type DecodingOptions, type TokenChoice } from "./sampling";

/** The longest context this educational loop allows (prompt + generated). */
export const MAX_CONTEXT = 32;

// #region generation-types
export interface GenerationOptions {
  decoding: DecodingOptions;
  /** Stop after this many new tokens (≥ 1). */
  maxNewTokens: number;
  /** Stop when this token is chosen (it is kept in the output). Omit for no EOS stop. */
  eosToken?: number;
  /** Seeds the uniform numbers used for sampling; ignored by greedy decoding. */
  seed: number;
  /** Use a KV cache (prefill + one-token steps) instead of re-running the whole sequence. */
  cache: boolean;
}

export interface GenerationStep {
  /** The position of the token being chosen. */
  position: number;
  /** The tokens the model saw when choosing it. */
  context: number[];
  choice: TokenChoice;
  /** Positions held in the KV cache after this step (0 without a cache). */
  cached: number;
}

export type StopReason = "eos" | "max-tokens" | "context-full";

export interface GenerationResult {
  prompt: number[];
  generated: number[];
  steps: GenerationStep[];
  stopReason: StopReason;
}
// #endregion

// #region generate
export function generate(prompt: readonly number[], model: ArchitectureModel, options: GenerationOptions): GenerationResult {
  if (prompt.length === 0) throw new AttentionError("too-long", "The prompt needs at least one token (usually <bos>).");
  if (!Number.isInteger(options.maxNewTokens) || options.maxNewTokens < 1) throw new AttentionError("invalid-dimension", `maxNewTokens must be a whole number of at least 1, not ${options.maxNewTokens}.`);
  if (prompt.length >= MAX_CONTEXT) throw new AttentionError("too-long", `The prompt fills the ${MAX_CONTEXT}-token context; nothing can be generated.`);
  const random = seededRandom(options.seed);
  const tokens = [...prompt];
  const steps: GenerationStep[] = [];
  let cache: KvCache | null = null;
  let logits: number[] = [];

  if (options.cache) {
    const first = prefill(tokens, model); //                 the whole prompt, in parallel
    cache = first.cache;
    logits = first.logits[first.logits.length - 1] ?? [];
  }
  for (;;) {
    if (!options.cache) logits = decoderOnlyForward(tokens, model).logits[tokens.length - 1] ?? []; // recompute everything
    const choice = chooseNextToken(logits, tokens, options.decoding, random);
    steps.push({ position: tokens.length, context: [...tokens], choice, cached: cache ? cacheLength(cache) : 0 });
    tokens.push(choice.token);
    const generated = tokens.length - prompt.length;
    const stopReason: StopReason | null = choice.token === options.eosToken ? "eos" : generated >= options.maxNewTokens ? "max-tokens" : tokens.length >= MAX_CONTEXT ? "context-full" : null;
    if (stopReason) return { prompt: [...prompt], generated: tokens.slice(prompt.length), steps, stopReason };
    if (cache) {
      const next = decodeStep(choice.token, cache, model); // one token against the cache
      cache = next.cache;
      logits = next.logits;
    }
  }
}
// #endregion
