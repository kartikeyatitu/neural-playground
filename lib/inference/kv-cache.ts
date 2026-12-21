/**
 * A key–value cache for the decoder-only model of Module 07. During generation each new token's
 * keys and values are computed once, appended to the cache, and reused by every later step. The
 * new token still attends to EVERY cached position: the cache removes recomputation of K and V
 * (and of the whole prefix), not attention over the growing context.
 *
 *   prefill  — one full forward pass over the prompt; its per-layer K and V fill the cache.
 *   decode   — one token at a time: compute q, k, v for the new position only, append k and v,
 *              attend q to all cached keys, finish the block, repeat for every layer.
 *
 * The cached and uncached paths compute the same numbers up to floating-point rounding; the tests
 * check they agree within 1e-10.
 */
import type { Matrix } from "../embeddings/vector-math";
import { AttentionError } from "../attention/errors";
import { concatenateHeads, resolveMultiHeadConfig, splitHeads } from "../attention/multi-head";
import { linearProjection } from "../attention/projection";
import { scaledDotProductAttention } from "../attention/scaled-dot-product";
import type { AttentionResult } from "../attention/types";
import { MAX_ATTENTION_SEQUENCE_LENGTH } from "../attention/limits";
import { createSinusoidalEncoding } from "../positional/sinusoidal";
import { decoderOnlyForward, vocabularyProjection, type ArchitectureModel } from "../architectures/architectures";
import { applyFeedForward, applyNorm } from "../transformer/block";
import { addResidual } from "../transformer/layers";

// #region kv-cache-types
/** One layer's cache: a key row and a value row per position, packed across heads [t × h·d_k]. */
export interface LayerCache {
  keys: readonly (readonly number[])[];
  values: readonly (readonly number[])[];
}

/** The cache of every layer. All layers always hold the same number of positions. */
export interface KvCache {
  layers: readonly LayerCache[];
}
// #endregion

// #region create-cache
/** An empty cache for a model with `layers` layers. */
export function createKvCache(layers: number): KvCache {
  if (!Number.isInteger(layers) || layers < 1) throw new AttentionError("invalid-dimension", `A cache needs at least one layer, not ${layers}.`);
  return { layers: Array.from({ length: layers }, () => ({ keys: [], values: [] })) };
}

/** The number of positions stored (the same in every layer). */
export function cacheLength(cache: KvCache): number {
  return cache.layers[0]?.keys.length ?? 0;
}
// #endregion

// #region append-to-cache
/**
 * Returns a NEW cache with one key row and one value row appended to `layer`. The old cache is
 * unchanged (rows are shared, not copied), so earlier steps can still be inspected.
 */
export function appendToCache(cache: KvCache, layer: number, key: readonly number[], value: readonly number[]): KvCache {
  const current = cache.layers[layer];
  if (!current) throw new AttentionError("invalid-dimension", `Layer ${layer} does not exist in a cache of ${cache.layers.length}.`);
  const width = current.keys[0]?.length ?? key.length;
  if (key.length !== width || value.length !== (current.values[0]?.length ?? value.length)) {
    throw new AttentionError("shape-mismatch", `Cached rows of layer ${layer} have ${width} values; the new key has ${key.length}.`);
  }
  if (current.keys.length >= MAX_ATTENTION_SEQUENCE_LENGTH) throw new AttentionError("too-long", `The cache is full (${MAX_ATTENTION_SEQUENCE_LENGTH} positions).`);
  const updated: LayerCache = { keys: [...current.keys, key], values: [...current.values, value] };
  return { layers: cache.layers.map((l, i) => (i === layer ? updated : l)) };
}
// #endregion

// #region prefill
/**
 * Prefill: one ordinary (parallel, causal) forward pass over the prompt. Each block's packed K and
 * V are exactly what the cache must hold, so they are copied in. Returns the prompt's logits too:
 * the last row gives the FIRST generated token (this is what time-to-first-token measures).
 */
export function prefill(prompt: readonly number[], model: ArchitectureModel): { cache: KvCache; logits: number[][] } {
  const run = decoderOnlyForward(prompt, model);
  const cache: KvCache = { layers: run.blocks.map((b) => ({ keys: b.attention.projected.key, values: b.attention.projected.value })) };
  return { cache, logits: run.logits };
}
// #endregion

export interface CachedLayerStep {
  /** The new position's query, key and value (packed across heads). */
  query: number[];
  key: number[];
  value: number[];
  /** Each head's attention of the one new query over every cached position: weights [1 × t]. */
  heads: AttentionResult[];
  output: number[];
}

// #region decode-step
/**
 * One cached decoding step: token `id` at position `cacheLength(cache)`. For every layer, compute
 * q, k, v for this position only, append k and v, attend q to ALL cached keys (no mask needed:
 * every cached position is in the past), then finish the block. Returns the logits of this
 * position and the grown cache.
 */
export function decodeStep(id: number, cache: KvCache, model: ArchitectureModel): { logits: number[]; cache: KvCache; layers: CachedLayerStep[] } {
  if (cache.layers.length !== model.decoderOnly.length) throw new AttentionError("shape-mismatch", `The cache has ${cache.layers.length} layers; the model has ${model.decoderOnly.length}.`);
  const table = model.embeddings.table;
  if (!Number.isInteger(id) || id < 0 || id >= table.length) throw new AttentionError("shape-mismatch", `Token id ${id} is not in the vocabulary of ${table.length} entries.`);
  const position = cacheLength(cache);
  if (!cache.layers.every((l) => l.keys.length === position && l.values.length === position)) {
    throw new AttentionError("shape-mismatch", `Every layer must cache the same ${position} positions, with one value row per key row.`);
  }
  const d = table[0]?.length ?? 0;
  const pe = createSinusoidalEncoding(position, d);
  let x: number[][] = [(table[id] ?? []).map((v, j) => v + (pe[j] ?? 0))]; // [1 × d]: this token only
  let grown = cache;
  const layers: CachedLayerStep[] = [];
  model.decoderOnly.forEach((params, l) => {
    const { weights, config } = params.attention;
    const heads = resolveMultiHeadConfig(config).heads;
    const pre = model.arrangement === "pre";
    const attentionInput = pre ? applyNorm(x, params.norm1).output : x;
    const query = linearProjection(attentionInput, weights.wq, weights.bq)[0] ?? [];
    const key = linearProjection(attentionInput, weights.wk, weights.bk)[0] ?? [];
    const value = linearProjection(attentionInput, weights.wv, weights.bv)[0] ?? [];
    grown = appendToCache(grown, l, key, value); //                        k, v computed once, kept
    const layerCache = grown.layers[l] ?? { keys: [], values: [] };
    const qs = splitHeads([query], heads);
    const ks = splitHeads(layerCache.keys, heads); //                      every cached position
    const vs = splitHeads(layerCache.values, heads);
    const results = qs.map((q, h) => scaledDotProductAttention(q, ks[h] ?? [], vs[h] ?? []));
    const attended = linearProjection(concatenateHeads(results.map((r) => r.output)), weights.wo, weights.bo);
    if (pre) {
      const hidden = addResidual(x, attended);
      x = addResidual(hidden, applyFeedForward(applyNorm(hidden, params.norm2).output, params.ffn).output);
    } else {
      const hidden = applyNorm(addResidual(x, attended), params.norm1).output;
      x = applyNorm(addResidual(hidden, applyFeedForward(hidden, params.ffn).output), params.norm2).output;
    }
    layers.push({ query, key, value, heads: results, output: [...(x[0] ?? [])] });
  });
  const final: Matrix = model.arrangement === "pre" ? applyNorm(x, model.finalNorm).output : x;
  return { logits: vocabularyProjection(final, model)[0] ?? [], cache: grown, layers };
}
// #endregion
