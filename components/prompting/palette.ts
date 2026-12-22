import type { MessageRole } from "@/lib/prompting/messages";
import type { PromptSectionId } from "@/lib/prompting/prompt-builder";

/**
 * Semantic colours for prompt components and message roles, shared by the Learn figures and both
 * labs. Colour is always a second cue: every component and role is also named in text.
 * Full class strings (not built from parts) so Tailwind can find them.
 */
export interface Tone {
  border: string;
  text: string;
  bg: string;
}

export const SECTION_TONES: Readonly<Record<PromptSectionId, Tone>> = {
  role: { border: "border-violet-400", text: "text-violet-300", bg: "bg-violet-400/10" },
  task: { border: "border-sky-400", text: "text-sky-300", bg: "bg-sky-400/10" },
  context: { border: "border-slate-400", text: "text-slate-300", bg: "bg-slate-400/10" },
  constraints: { border: "border-rose-400", text: "text-rose-300", bg: "bg-rose-400/10" },
  examples: { border: "border-amber-400", text: "text-amber-300", bg: "bg-amber-400/10" },
  outputFormat: { border: "border-emerald-400", text: "text-emerald-300", bg: "bg-emerald-400/10" },
};

export const ROLE_TONES: Readonly<Record<MessageRole, Tone>> = {
  system: { border: "border-teal-400", text: "text-teal-300", bg: "bg-teal-400/10" },
  developer: { border: "border-indigo-400", text: "text-indigo-300", bg: "bg-indigo-400/10" },
  user: { border: "border-sky-400", text: "text-sky-300", bg: "bg-sky-400/10" },
  assistant: { border: "border-emerald-400", text: "text-emerald-300", bg: "bg-emerald-400/10" },
  tool: { border: "border-orange-400", text: "text-orange-300", bg: "bg-orange-400/10" },
};
