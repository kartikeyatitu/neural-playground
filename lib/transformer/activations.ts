/**
 * Activation functions of Transformer feed-forward networks, applied element by element.
 *
 *   ReLU(x) = max(0, x)
 *   GELU(x) = x · Φ(x) = ½ · x · (1 + erf(x / √2))          exact (PyTorch approximate="none")
 *   GELU_tanh(x) = ½ · x · (1 + tanh(√(2/π) · (x + 0.044715 x³)))   approximate="tanh" (GPT-2, BERT code)
 *   SiLU(x) = x · σ(x) = x / (1 + e^(−x))                      also called Swish (β = 1)
 *
 * JavaScript has no Math.erf, so erf is computed here to near machine precision (see erf below).
 * References: Hendrycks & Gimpel, “Gaussian Error Linear Units” (2016); Ramachandran et al.,
 * “Searching for Activation Functions” (2017); Elfwing et al. (2018) for SiLU.
 */
import type { Matrix } from "../embeddings/vector-math";
import { AttentionError } from "../attention/errors";
import { assertMatrix } from "../attention/validate";

export type ActivationName = "relu" | "gelu" | "gelu-tanh" | "silu";

export const ACTIVATIONS: readonly { name: ActivationName; label: string }[] = [
  { name: "relu", label: "ReLU" },
  { name: "gelu", label: "GELU (exact)" },
  { name: "gelu-tanh", label: "GELU (tanh approximation)" },
  { name: "silu", label: "SiLU / Swish" },
];

// #region erf
/**
 * The error function erf(x) = (2/√π) ∫₀ˣ e^(−t²) dt, accurate to about 1e-15.
 * |x| < 2.5: its Taylor series. Larger |x|: erf = 1 − erfc, with erfc from its continued fraction
 * (evaluated from the bottom up). Beyond |x| = 6, erf(x) = ±1 to double precision.
 */
export function erf(x: number): number {
  if (!Number.isFinite(x)) {
    if (Number.isNaN(x)) throw new AttentionError("non-finite", "erf needs a number, not NaN.");
    return Math.sign(x);
  }
  const a = Math.abs(x);
  if (a >= 6) return Math.sign(x);
  if (a < 2.5) {
    // erf(x) = 2/√π · Σ (−1)ⁿ x^(2n+1) / (n! (2n+1))
    let term = x; // (−1)ⁿ x^(2n+1) / n!
    let sum = x;
    for (let n = 1; n < 80; n++) {
      term *= (-x * x) / n;
      const next = term / (2 * n + 1);
      sum += next;
      if (Math.abs(next) < 1e-17 * Math.abs(sum)) break;
    }
    return (2 / Math.sqrt(Math.PI)) * sum;
  }
  // erfc(a) = e^(−a²)/√π · 1 / (a + (1/2) / (a + 1 / (a + (3/2) / (a + 2 / (a + …)))))
  let fraction = a;
  for (let k = 60; k >= 1; k--) fraction = a + k / 2 / fraction;
  const erfc = Math.exp(-a * a) / Math.sqrt(Math.PI) / fraction;
  return Math.sign(x) * (1 - erfc);
}
// #endregion

// #region activations
/** max(0, x). Derivative 0 for x < 0: negative inputs are switched off completely. */
export function relu(x: number): number {
  return x > 0 ? x : 0;
}

/** Exact GELU: x · Φ(x), where Φ is the standard normal CDF. */
export function gelu(x: number): number {
  return 0.5 * x * (1 + erf(x / Math.SQRT2));
}

/** GELU's tanh approximation, used by GPT-2 and the original BERT code. Within about 0.0005 of exact GELU (largest near x ≈ ±2). */
export function geluTanh(x: number): number {
  return 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x)));
}

/** σ(x) = 1 / (1 + e^(−x)), written so e^(…) never overflows for large |x|. */
export function sigmoid(x: number): number {
  if (x >= 0) return 1 / (1 + Math.exp(-x));
  const e = Math.exp(x);
  return e / (1 + e);
}

/** SiLU (Swish with β = 1): x · σ(x). Smooth, slightly negative for x < 0, minimum ≈ −0.278 at x ≈ −1.278. */
export function silu(x: number): number {
  return x * sigmoid(x);
}
// #endregion

const FUNCTIONS: Record<ActivationName, (x: number) => number> = { relu, gelu, "gelu-tanh": geluTanh, silu };

// #region apply-activation
/** The named activation applied to every entry of a matrix. Returns a new matrix. */
export function applyActivation(matrix: Matrix, activation: ActivationName): number[][] {
  assertMatrix(matrix, "The activation input");
  const f = FUNCTIONS[activation];
  if (f === undefined) throw new AttentionError("invalid-dimension", `Unknown activation “${String(activation)}”.`);
  return matrix.map((row) => row.map((value) => f(value)));
}
// #endregion

/** One activation by name, for single numbers (charts and runners). */
export function activate(x: number, activation: ActivationName): number {
  const f = FUNCTIONS[activation];
  if (f === undefined) throw new AttentionError("invalid-dimension", `Unknown activation “${String(activation)}”.`);
  if (!Number.isFinite(x)) throw new AttentionError("non-finite", "Activations need finite numbers.");
  return f(x);
}
