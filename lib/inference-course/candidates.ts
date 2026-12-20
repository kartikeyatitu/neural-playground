/**
 * Candidate implementations for the LLM Inference Implement exercises. Exactly one candidate per
 * exercise is correct; the others contain realistic bugs. Each `// #region` is shown on the page
 * and is the code that runs. Steps covered by other lessons call the tested library.
 */
import { MODEL, SUPPRESS } from "../../content/llm-inference/example-data";
import { decoderOnlyForward } from "../architectures/architectures";
import { scaledDotProductAttention } from "../attention/scaled-dot-product";
import { greedyToken } from "../inference/sampling";
import type { LayerCache } from "../inference/kv-cache";

type Rows = readonly (readonly number[])[];
const allowed = (v: number) => Array.from({ length: v }, (_, i) => !SUPPRESS.includes(i));
const lastLogits = (tokens: readonly number[]) => decoderOnlyForward(tokens, MODEL).logits[tokens.length - 1] ?? [];

// ── Lesson 1: stable softmax ───────────────────────────────────────────────

// #region softmax-v1
export function softmaxV1(z: readonly number[]): number[] {
  const exps = z.map((v) => Math.exp(v));
  const total = exps.reduce((s, e) => s + e, 0);
  return exps.map((e) => e / total);
}
// #endregion

// #region softmax-v2
export function softmaxV2(z: readonly number[]): number[] {
  const max = Math.max(...z);
  const exps = z.map((v) => Math.exp(v - max));
  const total = exps.reduce((s, e) => s + e, 0);
  return exps.map((e) => e / total);
}
// #endregion

// #region softmax-v3
export function softmaxV3(z: readonly number[]): number[] {
  const max = Math.max(...z);
  return z.map((v) => Math.exp(v - max));
}
// #endregion

// ── Lesson 2: greedy decoding ──────────────────────────────────────────────

// #region greedy-v1
export function greedyV1(logits: readonly number[]): number {
  return Math.max(...logits);
}
// #endregion

// #region greedy-v2
export function greedyV2(logits: readonly number[]): number {
  let best = 0;
  for (let i = 1; i < logits.length; i++) if ((logits[i] ?? -Infinity) >= (logits[best] ?? -Infinity)) best = i;
  return best;
}
// #endregion

// #region greedy-v3
export function greedyV3(logits: readonly number[]): number {
  let best = 0;
  for (let i = 1; i < logits.length; i++) if ((logits[i] ?? -Infinity) > (logits[best] ?? -Infinity)) best = i;
  return best;
}
// #endregion

// ── Lesson 3: temperature ──────────────────────────────────────────────────

const stable = (z: readonly number[]) => {
  const max = Math.max(...z);
  const exps = z.map((v) => Math.exp(v - max));
  const total = exps.reduce((s, e) => s + e, 0);
  return exps.map((e) => e / total);
};

// #region temperature-v1
export function temperatureV1(z: readonly number[], t: number): number[] {
  return stable(z.map((v) => v / t));
}
// #endregion

// #region temperature-v2
export function temperatureV2(z: readonly number[], t: number): number[] {
  return stable(z.map((v) => v * t));
}
// #endregion

// #region temperature-v3
export function temperatureV3(z: readonly number[], t: number): number[] {
  return stable(z).map((p) => p / t);
}
// #endregion

// ── Lesson 4: top-k ────────────────────────────────────────────────────────

const byProbability = (p: readonly number[]) => [...p.keys()].sort((a, b) => (p[b] ?? 0) - (p[a] ?? 0) || a - b);

// #region top-k-v1
export function topKV1(p: readonly number[], k: number): number[] {
  const keep = byProbability(p).slice(0, k);
  return p.map((v, i) => (keep.includes(i) ? v : 0));
}
// #endregion

// #region top-k-v2
export function topKV2(p: readonly number[], k: number): number[] {
  const keep = byProbability(p).slice(0, k);
  const mass = keep.reduce((s, i) => s + (p[i] ?? 0), 0);
  return p.map((v, i) => (keep.includes(i) ? v / mass : 0));
}
// #endregion

// #region top-k-v3
export function topKV3(p: readonly number[], k: number): number[] {
  const mass = p.slice(0, k).reduce((s, v) => s + v, 0);
  return p.map((v, i) => (i < k ? v / mass : 0));
}
// #endregion

// ── Lesson 5: top-p ────────────────────────────────────────────────────────

// #region top-p-v1
export function topPV1(p: readonly number[], threshold: number): boolean[] {
  const kept = p.map(() => false);
  let mass = 0;
  for (const i of byProbability(p)) {
    if (mass + (p[i] ?? 0) > threshold) break;
    kept[i] = true;
    mass += p[i] ?? 0;
  }
  return kept;
}
// #endregion

// #region top-p-v2
export function topPV2(p: readonly number[], threshold: number): boolean[] {
  const kept = p.map(() => false);
  let mass = 0;
  for (const i of p.keys()) {
    if (mass >= threshold) break;
    kept[i] = true;
    mass += p[i] ?? 0;
  }
  return kept;
}
// #endregion

// #region top-p-v3
export function topPV3(p: readonly number[], threshold: number): boolean[] {
  const kept = p.map(() => false);
  let mass = 0;
  for (const i of byProbability(p)) {
    if (mass >= threshold) break;
    kept[i] = true;
    mass += p[i] ?? 0;
  }
  return kept;
}
// #endregion

// ── Lesson 6: inverse-CDF sampling ─────────────────────────────────────────

// #region sample-v1
export function sampleV1(p: readonly number[], u: number): number {
  let cumulative = 0;
  for (let i = 0; i < p.length; i++) {
    cumulative += p[i] ?? 0;
    if (u < cumulative) return i;
  }
  return p.length - 1;
}
// #endregion

// #region sample-v2
export function sampleV2(p: readonly number[], u: number): number {
  let cumulative = 0;
  for (let i = 0; i < p.length; i++) {
    cumulative += p[i] ?? 0;
    if (u <= cumulative) return i;
  }
  return p.length - 1;
}
// #endregion

// #region sample-v3
export function sampleV3(p: readonly number[], u: number): number {
  for (let i = 0; i < p.length; i++) {
    if (u < (p[i] ?? 0)) return i;
  }
  return p.length - 1;
}
// #endregion

// ── Lesson 7: repetition penalty ───────────────────────────────────────────

// #region penalty-v1
export function penaltyV1(z: readonly number[], history: readonly number[], theta: number): number[] {
  return z.map((v, i) => (history.includes(i) ? v / theta : v));
}
// #endregion

// #region penalty-v2
export function penaltyV2(z: readonly number[], history: readonly number[], theta: number): number[] {
  return z.map((v, i) => (history.includes(i) ? (v > 0 ? v / theta : v * theta) : v));
}
// #endregion

// #region penalty-v3
export function penaltyV3(z: readonly number[], history: readonly number[], theta: number): number[] {
  const out = [...z];
  for (const id of history) out[id] = (out[id] ?? 0) > 0 ? (out[id] ?? 0) / theta : (out[id] ?? 0) * theta;
  return out;
}
// #endregion

// ── Lesson 8: a greedy generation loop ─────────────────────────────────────

// #region loop-v1
export function loopV1(prompt: readonly number[], maxNewTokens: number, eos: number): number[] {
  const generated: number[] = [];
  while (generated.length < maxNewTokens) {
    const logits = lastLogits(prompt);
    const token = greedyToken(logits, allowed(logits.length));
    generated.push(token);
    if (token === eos) break;
  }
  return generated;
}
// #endregion

// #region loop-v2
export function loopV2(prompt: readonly number[], maxNewTokens: number, eos: number): number[] {
  const tokens = [...prompt];
  const generated: number[] = [];
  while (generated.length <= maxNewTokens) {
    const logits = lastLogits(tokens);
    const token = greedyToken(logits, allowed(logits.length));
    tokens.push(token);
    generated.push(token);
    if (token === eos) break;
  }
  return generated;
}
// #endregion

// #region loop-v3
export function loopV3(prompt: readonly number[], maxNewTokens: number, eos: number): number[] {
  const tokens = [...prompt];
  const generated: number[] = [];
  while (generated.length < maxNewTokens) {
    const logits = lastLogits(tokens);
    const token = greedyToken(logits, allowed(logits.length));
    tokens.push(token);
    generated.push(token);
    if (token === eos) break;
  }
  return generated;
}
// #endregion

// ── Lesson 9: appending to a KV cache ──────────────────────────────────────

// #region append-v1
export function appendV1(cache: LayerCache, key: readonly number[], value: readonly number[]): LayerCache {
  return { keys: [...cache.keys, key], values: [...cache.values, value] };
}
// #endregion

// #region append-v2
export function appendV2(cache: LayerCache, key: readonly number[], value: readonly number[]): LayerCache {
  const keys = cache.keys as (readonly number[])[];
  const values = cache.values as (readonly number[])[];
  keys.push(key);
  values.push(value);
  return { keys, values };
}
// #endregion

// #region append-v3
export function appendV3(cache: LayerCache, key: readonly number[], value: readonly number[]): LayerCache {
  return { keys: [key], values: [value] };
}
// #endregion

// ── Lesson 10: one head of cached attention ────────────────────────────────

// #region cached-head-v1
export function cachedHeadV1(query: readonly number[], keys: Rows, values: Rows): number[] {
  const last = keys.length - 1;
  return scaledDotProductAttention([query], keys.slice(last), values.slice(last)).output[0] ?? [];
}
// #endregion

// #region cached-head-v2
export function cachedHeadV2(query: readonly number[], keys: Rows, values: Rows): number[] {
  return scaledDotProductAttention([query], keys, values).output[0] ?? [];
}
// #endregion

// #region cached-head-v3
export function cachedHeadV3(query: readonly number[], keys: Rows, values: Rows): number[] {
  return scaledDotProductAttention([query], keys, values, { scale: 1 }).output[0] ?? [];
}
// #endregion

// ── Lesson 11: KV-cache memory ─────────────────────────────────────────────

export interface CacheShape {
  layers: number;
  queryHeads: number;
  kvHeads: number;
  headDim: number;
  tokens: number;
  bytesPerValue: number;
}

// #region cache-bytes-v1
export function cacheBytesV1({ layers, kvHeads, headDim, tokens, bytesPerValue }: CacheShape): number {
  return layers * kvHeads * headDim * tokens * bytesPerValue;
}
// #endregion

// #region cache-bytes-v2
export function cacheBytesV2({ layers, queryHeads, headDim, tokens, bytesPerValue }: CacheShape): number {
  return 2 * layers * queryHeads * headDim * tokens * bytesPerValue;
}
// #endregion

// #region cache-bytes-v3
export function cacheBytesV3({ layers, kvHeads, headDim, tokens, bytesPerValue }: CacheShape): number {
  return 2 * layers * kvHeads * headDim * tokens * bytesPerValue;
}
// #endregion

// ── Lesson 12: time per output token ───────────────────────────────────────

// #region tpot-v1
export function tpotV1(times: readonly number[]): number {
  const first = times[0] ?? 0;
  const last = times[times.length - 1] ?? 0;
  return (last - first) / (times.length - 1);
}
// #endregion

// #region tpot-v2
export function tpotV2(times: readonly number[]): number {
  const first = times[0] ?? 0;
  const last = times[times.length - 1] ?? 0;
  return (last - first) / times.length;
}
// #endregion

// #region tpot-v3
export function tpotV3(times: readonly number[]): number {
  const last = times[times.length - 1] ?? 0;
  return last / times.length;
}
// #endregion
