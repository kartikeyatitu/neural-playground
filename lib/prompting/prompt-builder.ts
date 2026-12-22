/**
 * Deterministic prompt construction for the Prompt Fundamentals module.
 *
 * Everything here is a pure function: the same configuration always gives the same text, and no
 * model is called. What a model would *do* with the text is a separate, non-deterministic step
 * that this module never simulates.
 */

// #region prompt-section-ids
/** The six prompt components, in the order they are assembled. */
export const PROMPT_SECTION_IDS = ["role", "task", "context", "constraints", "examples", "outputFormat"] as const;

/** A string literal union derived from the array: "role" | "task" | … | "outputFormat". */
export type PromptSectionId = (typeof PROMPT_SECTION_IDS)[number];

/** The heading written above each section in the assembled prompt. */
export const PROMPT_SECTION_HEADINGS: Readonly<Record<PromptSectionId, string>> = {
  role: "ROLE",
  task: "TASK",
  context: "CONTEXT",
  constraints: "CONSTRAINTS",
  examples: "EXAMPLES",
  outputFormat: "OUTPUT FORMAT",
};
// #endregion

// #region prompt-config
/**
 * The text of each component. Every property is optional (`?`): a prompt may have no role, no
 * examples and so on. With `exactOptionalPropertyTypes`, a missing property and one explicitly set
 * to `undefined` are different, so callers leave unused components out.
 */
export interface PromptConfig {
  readonly role?: string;
  readonly task?: string;
  readonly context?: string;
  readonly constraints?: string;
  readonly examples?: string;
  readonly outputFormat?: string;
}

/** One component that made it into the prompt: its id, heading and cleaned-up text. */
export interface PromptSection {
  readonly id: PromptSectionId;
  readonly heading: string;
  readonly content: string;
}
// #endregion

// #region normalize-content
/**
 * Cleans one component's text: Windows line endings become "\n", and blank lines and spaces at the
 * start and end are removed. Line breaks inside the text are kept, so multi-line context survives.
 * A missing or whitespace-only component becomes "".
 */
export function normalizeContent(text: string | undefined): string {
  return (text ?? "").replace(/\r\n?/g, "\n").trim();
}
// #endregion

// #region prompt-sections
/**
 * The components that will appear in the prompt, in the fixed order of PROMPT_SECTION_IDS.
 * `excluded` lists components switched off by the learner (an ablation). Empty components are
 * dropped as well, so the prompt never contains a heading with nothing under it.
 */
export function promptSections(config: PromptConfig, excluded: readonly PromptSectionId[] = []): PromptSection[] {
  return PROMPT_SECTION_IDS.filter((id) => !excluded.includes(id))
    .map((id) => ({ id, heading: PROMPT_SECTION_HEADINGS[id], content: normalizeContent(config[id]) }))
    .filter((section) => section.content !== "");
}
// #endregion

// #region build-prompt
/** One section as text: its heading on the first line, its content below. */
export function renderSection(section: PromptSection): string {
  const { heading, content } = section; // object destructuring
  return `${heading}\n${content}`; // template literal
}

/** The complete prompt: rendered sections separated by one blank line. */
export function buildPrompt(config: PromptConfig, excluded: readonly PromptSectionId[] = []): string {
  return promptSections(config, excluded).map(renderSection).join("\n\n");
}
// #endregion

// #region count-characters
export interface TextStats {
  /** Unicode code points: "é" is 1, "🙂" is 1. Not UTF-16 units and not tokens. */
  characters: number;
  /** Lines separated by "\n"; 0 for empty text. */
  lines: number;
}

/**
 * Counts code points, not `text.length`: JavaScript strings are UTF-16, so `"🙂".length` is 2.
 * `Array.from` iterates by code point. (A composed emoji such as a family can still be several
 * code points.) Token counts depend on a specific tokenizer and are never estimated here.
 */
export function textStats(text: string): TextStats {
  return { characters: Array.from(text).length, lines: text === "" ? 0 : text.split("\n").length };
}
// #endregion

// #region validate-prompt
export type PromptIssueCode = "missing-task" | "section-too-long" | "prompt-too-long" | "no-output-format";

export interface PromptIssue {
  code: PromptIssueCode;
  /** "error": the prompt cannot do its job. "warning": it can, but leaves something open. */
  severity: "error" | "warning";
  section?: PromptSectionId;
  message: string;
}

/** Playground limits to keep the editor responsive. They are not model context limits. */
export const MAX_SECTION_CHARACTERS = 4_000;
export const MAX_PROMPT_CHARACTERS = 12_000;

/** Checks the prompt that would be sent (after exclusions). Returns every issue, errors first. */
export function validatePrompt(config: PromptConfig, excluded: readonly PromptSectionId[] = []): PromptIssue[] {
  const sections = promptSections(config, excluded);
  const has = (id: PromptSectionId) => sections.some((section) => section.id === id);
  const issues: PromptIssue[] = [];

  if (!has("task")) {
    issues.push({ code: "missing-task", severity: "error", section: "task", message: "The prompt has no task, so nothing says what the model should do." });
  }
  for (const section of sections) {
    if (textStats(section.content).characters > MAX_SECTION_CHARACTERS) {
      issues.push({ code: "section-too-long", severity: "error", section: section.id, message: `${section.heading} is longer than ${MAX_SECTION_CHARACTERS.toLocaleString("en-US")} characters, this playground's limit for one section.` });
    }
  }
  if (textStats(buildPrompt(config, excluded)).characters > MAX_PROMPT_CHARACTERS) {
    issues.push({ code: "prompt-too-long", severity: "error", message: `The prompt is longer than ${MAX_PROMPT_CHARACTERS.toLocaleString("en-US")} characters, this playground's limit.` });
  }
  if (has("task") && !has("outputFormat")) {
    issues.push({ code: "no-output-format", severity: "warning", section: "outputFormat", message: "No output format: any shape of answer satisfies the prompt." });
  }
  return issues.sort((a, b) => (a.severity === b.severity ? 0 : a.severity === "error" ? -1 : 1));
}
// #endregion

// #region ablate-prompt
export interface PromptAblation {
  /** Every non-empty component. */
  complete: string;
  /** The same prompt without the excluded components. */
  modified: string;
  /** Non-empty components that the exclusion removed (excluding an empty one changes nothing). */
  removed: PromptSection[];
  kept: PromptSection[];
}

/** Splits the complete prompt's sections into those kept and those removed. Returns a tuple. */
export function partitionSections(config: PromptConfig, excluded: readonly PromptSectionId[]): [PromptSection[], PromptSection[]] {
  const all = promptSections(config);
  return [all.filter((s) => !excluded.includes(s.id)), all.filter((s) => excluded.includes(s.id))];
}

/** Compares the complete prompt with the prompt after removing `excluded`. */
export function ablatePrompt(config: PromptConfig, excluded: readonly PromptSectionId[]): PromptAblation {
  const [kept, removed] = partitionSections(config, excluded); // array destructuring of the tuple
  return { complete: buildPrompt(config), modified: buildPrompt(config, excluded), removed, kept };
}
// #endregion

/** What each component tells the model, used to explain what removing it leaves open. */
export const SECTION_PURPOSE: Readonly<Record<PromptSectionId, { adds: string; withoutIt: string }>> = {
  role: {
    adds: "Sets the perspective and expertise to answer from, which shifts vocabulary, conventions and level of detail.",
    withoutIt: "The model chooses its own perspective; dialect, conventions and depth are left open.",
  },
  task: {
    adds: "States what to produce. Every other component refines this one.",
    withoutIt: "Nothing says what to do: the model can only guess from the other components.",
  },
  context: {
    adds: "Supplies facts the model cannot know, such as your schema, document or policy.",
    withoutIt: "The model has to invent or assume the facts it needs, such as table and column names.",
  },
  constraints: {
    adds: "Rules out answers that would otherwise satisfy the task.",
    withoutIt: "Answers that break your unstated rules are now equally valid responses.",
  },
  examples: {
    adds: "Shows an input and the expected output, which demonstrates format and edge cases better than a description.",
    withoutIt: "The prompt is zero-shot: the format must come from the description alone.",
  },
  outputFormat: {
    adds: "Fixes the shape of the answer so a person or a program can rely on it.",
    withoutIt: "Explanations, Markdown fences or prose around the answer all satisfy the prompt.",
  },
};
