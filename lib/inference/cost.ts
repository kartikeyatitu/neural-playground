/**
 * Back-of-the-envelope cost of generation: KV-cache memory, multiplications per step with and
 * without a cache, and the latency metrics serving systems report (time to first token, time per
 * output token, throughput). Counts are multiplications in the big matrix products; norms,
 * softmax and additions are left out. Timelines come from a simple illustrative model, not a
 * measurement.
 */
import { AttentionError } from "../attention/errors";

const whole = (value: number, name: string, min = 1) => {
  if (!Number.isSafeInteger(value) || value < min) throw new AttentionError("invalid-dimension", `${name} must be a whole number of at least ${min}, not ${value}.`);
};

// #region kv-cache-memory
export interface KvCacheShape {
  layers: number;
  /** KV heads (fewer than query heads with grouped-query attention). */
  kvHeads: number;
  headDim: number;
  tokens: number;
  batch?: number;
  /** 2 for fp16/bf16, 4 for fp32, 1 for int8. */
  bytesPerValue?: number;
}

/** Bytes = 2 (K and V) × layers × kvHeads × headDim × tokens × batch × bytesPerValue. */
export function kvCacheBytes(shape: KvCacheShape): number {
  const { layers, kvHeads, headDim, tokens, batch = 1, bytesPerValue = 2 } = shape;
  whole(layers, "layers");
  whole(kvHeads, "kvHeads");
  whole(headDim, "headDim");
  whole(tokens, "tokens", 0);
  whole(batch, "batch");
  if (!(bytesPerValue > 0) || !Number.isFinite(bytesPerValue)) throw new AttentionError("invalid-scale", `bytesPerValue must be above 0, not ${bytesPerValue}.`);
  const bytes = 2 * layers * kvHeads * headDim * tokens * batch * bytesPerValue;
  if (!Number.isSafeInteger(bytes)) throw new AttentionError("too-large", "This cache is too large to count exactly.");
  return bytes;
}
// #endregion

// #region step-multiplications
export interface DecoderCostConfig {
  dModel: number;
  dFf: number;
  layers: number;
  vocabSize: number;
  /** Width of K and V (kvHeads × headDim); smaller than d_model with grouped-query attention. Default d_model. */
  kvDim?: number;
  /** 2 for a standard FFN, 3 for SwiGLU (gate, up, down). Default 2. */
  ffnMatrices?: 2 | 3;
}

/**
 * Multiplications to produce ONE next token when the context holds `context` tokens.
 *   cached:   per layer 4d² (q, k, v, o for the new token) + 2·d·d_ff + 2·t·d (scores and
 *             weighted sum over all t cached positions), plus d·V for the head;
 *   uncached: every one of the t positions is recomputed: t·(4d² + 2·d·d_ff) + 2·t²·d per layer.
 * With grouped-query attention K and V are kvDim wide (2d² + 2·d·kvDim); SwiGLU has 3·d·d_ff.
 * The attention term grows with t in BOTH cases: caching does not shorten the context.
 */
export function stepMultiplications(context: number, config: DecoderCostConfig, cached: boolean): number {
  whole(context, "The context length");
  const { dModel: d, dFf, layers, vocabSize, kvDim = config.dModel, ffnMatrices = 2 } = config;
  for (const [v, n] of [[d, "d_model"], [dFf, "d_ff"], [layers, "layers"], [vocabSize, "V"], [kvDim, "the K/V width"]] as const) whole(v, n);
  const perToken = 2 * d * d + 2 * d * kvDim + ffnMatrices * d * dFf; // Q and O, K and V, the FFN
  const perLayer = cached ? perToken + 2 * context * d : context * perToken + 2 * context * context * d;
  return layers * perLayer + d * vocabSize;
}

/** Total multiplications to generate `newTokens` after a prompt of `promptLength`, both ways. */
export function generationMultiplications(promptLength: number, newTokens: number, config: DecoderCostConfig) {
  whole(promptLength, "The prompt length");
  whole(newTokens, "The number of new tokens");
  let uncached = 0;
  let cached = stepMultiplications(promptLength, config, false); // prefill = one full pass over the prompt
  for (let s = 0; s < newTokens; s++) uncached += stepMultiplications(promptLength + s, config, false);
  for (let s = 1; s < newTokens; s++) cached += stepMultiplications(promptLength + s, config, true);
  return { cached, uncached, speedup: uncached / cached };
}
// #endregion

// #region latency-metrics
export interface LatencyMetrics {
  /** Time to first token: request start → first token. */
  ttftMs: number;
  /** Time per output token after the first: (last − first) / (N − 1); null for one token. */
  tpotMs: number | null;
  /** End-to-end latency: start → last token. */
  totalMs: number;
  /** Output tokens per second over the whole request. */
  tokensPerSecond: number;
}

/** Metrics from the arrival time (ms after the request started) of each generated token. */
export function latencyMetrics(tokenTimesMs: readonly number[]): LatencyMetrics {
  if (tokenTimesMs.length === 0) throw new AttentionError("empty-vector", "Give the arrival time of at least one token.");
  if (!tokenTimesMs.every((t, i) => Number.isFinite(t) && t > 0 && (i === 0 || t >= (tokenTimesMs[i - 1] ?? 0)))) {
    throw new AttentionError("invalid-scale", "Arrival times must be positive, finite and non-decreasing.");
  }
  const first = tokenTimesMs[0] ?? 0;
  const last = tokenTimesMs[tokenTimesMs.length - 1] ?? 0;
  const n = tokenTimesMs.length;
  return { ttftMs: first, tpotMs: n > 1 ? (last - first) / (n - 1) : null, totalMs: last, tokensPerSecond: n / (last / 1000) };
}
// #endregion

// #region illustrative-timeline
export interface TimelineModel {
  /** Prefill cost per prompt token (prompt tokens are processed in parallel, so this is small). */
  prefillMsPerToken: number;
  /** Fixed cost of one decoding step (reading the weights). */
  decodeMsPerStep: number;
  /** Extra cost per token already in the context (attention over the cache). */
  decodeMsPerContextToken: number;
}

/** Arrival times of `newTokens` tokens under a simple ILLUSTRATIVE cost model (not a measurement). */
export function illustrativeTimeline(promptLength: number, newTokens: number, model: TimelineModel): number[] {
  whole(promptLength, "The prompt length");
  whole(newTokens, "The number of new tokens");
  if (![model.prefillMsPerToken, model.decodeMsPerStep, model.decodeMsPerContextToken].every((v) => Number.isFinite(v) && v >= 0)) {
    throw new AttentionError("invalid-scale", "Every timing must be a finite number of milliseconds, at least 0.");
  }
  const times: number[] = [];
  let now = model.decodeMsPerStep + promptLength * model.prefillMsPerToken; // the first token comes out of the prefill
  times.push(now);
  for (let s = 1; s < newTokens; s++) {
    now += model.decodeMsPerStep + (promptLength + s) * model.decodeMsPerContextToken;
    times.push(now);
  }
  return times;
}
// #endregion
