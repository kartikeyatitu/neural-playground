/** Helpers shared by the attention tests. Not imported by application code. */

/** The `problem` of the AttentionError (or other tagged error) `fn` throws, or "no error". */
export function problemOf(fn: () => unknown): string {
  try {
    fn();
  } catch (error) {
    return (error as { problem?: string }).problem ?? "untagged error";
  }
  return "no error";
}

/** A repeatable pseudo-random generator (linear congruential), values in [0, 1). */
export function seededRandom(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1_664_525) + 1_013_904_223) >>> 0;
    return state / 2 ** 32;
  };
}

/** A rows × columns matrix of values in [−spread, spread). */
export function randomMatrix(random: () => number, rows: number, columns: number, spread = 2): number[][] {
  return Array.from({ length: rows }, () => Array.from({ length: columns }, () => (random() * 2 - 1) * spread));
}

/** A random ordering of 0 … n−1 (Fisher–Yates). */
export function randomPermutation(random: () => number, n: number): number[] {
  const order = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [order[i], order[j]] = [order[j] ?? 0, order[i] ?? 0];
  }
  return order;
}

/** Rows of `matrix` reordered: result[i] = matrix[order[i]]. */
export function permute<T>(rows: readonly T[], order: readonly number[]): T[] {
  return order.map((index) => rows[index] as T);
}

/** Largest absolute difference between two equally shaped matrices. */
export function maxDifference(a: readonly (readonly number[])[], b: readonly (readonly number[])[]): number {
  let max = 0;
  a.forEach((row, i) =>
    row.forEach((value, j) => {
      max = Math.max(max, Math.abs(value - (b[i]?.[j] ?? Number.NaN)));
    }),
  );
  return Number.isNaN(max) ? Infinity : max;
}

/** True when every value is a finite number. */
export function allFinite(matrix: readonly (readonly number[])[]): boolean {
  return matrix.every((row) => row.every(Number.isFinite));
}
