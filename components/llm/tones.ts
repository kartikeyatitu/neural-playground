import type { Tone } from "@/content/llm/figure-types";

/**
 * The platform's semantic colours for model components, shared by the Modules 06–08 figures and the
 * curriculum map. Plain data (no "use client"), so Server Components can use it too. Colour is never
 * the only signal: every use also labels the part in text.
 */
export const TONES: Record<Tone, { hex: string; text: string; border: string }> = {
  input: { hex: "#cbd5e1", text: "text-slate-300", border: "border-slate-400" },
  attention: { hex: "#38bdf8", text: "text-sky-300", border: "border-sky-400" },
  ffn: { hex: "#a78bfa", text: "text-violet-300", border: "border-violet-400" },
  norm: { hex: "#2dd4bf", text: "text-teal-300", border: "border-teal-400" },
  residual: { hex: "#fbbf24", text: "text-amber-300", border: "border-amber-400" },
  output: { hex: "#34d399", text: "text-emerald-300", border: "border-emerald-400" },
  logits: { hex: "#fb7185", text: "text-rose-300", border: "border-rose-400" },
  cache: { hex: "#fb923c", text: "text-orange-300", border: "border-orange-400" },
  muted: { hex: "#64748b", text: "text-slate-400", border: "border-slate-500" },
};
