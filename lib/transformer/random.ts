/**
 * A small seeded pseudo-random generator (mulberry32) for reproducible educational randomness:
 * dropout masks here, token sampling in the inference module. The same seed always gives the same
 * sequence, so labs, lessons and tests agree. Not cryptographically secure, and not meant to be.
 */

// #region seeded-random
/** Returns a function giving numbers in [0, 1), the same sequence for the same seed. */
export function seededRandom(seed: number): () => number {
  let state = Math.trunc(seed) >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
// #endregion
