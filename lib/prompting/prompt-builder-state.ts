/**
 * State of the Prompt Builder: a pure reducer plus a derived view. No React here, so every
 * transition is unit-tested directly. The component keeps this state in `useReducer` and computes
 * everything else (prompt text, counts, issues, ablation) from it on each render.
 */
import { PROMPT_PRESETS, getPromptPreset, type PromptPresetId } from "../../content/prompt-engineering/prompt-presets";
import {
  PROMPT_SECTION_IDS,
  SECTION_PURPOSE,
  ablatePrompt,
  buildPrompt,
  normalizeContent,
  promptSections,
  textStats,
  validatePrompt,
  type PromptAblation,
  type PromptConfig,
  type PromptIssue,
  type PromptSection,
  type PromptSectionId,
  type TextStats,
} from "./prompt-builder";

// #region builder-state
export interface PromptBuilderState {
  presetId: PromptPresetId;
  /** The text in each editor, exactly as typed (cleaned only when the prompt is built). */
  sections: Readonly<Record<PromptSectionId, string>>;
  /** Components switched off: the ablation. */
  excluded: readonly PromptSectionId[];
}

export type PromptBuilderAction =
  | { type: "edit"; id: PromptSectionId; text: string }
  | { type: "toggle"; id: PromptSectionId }
  | { type: "preset"; presetId: PromptPresetId }
  | { type: "reset" };

export function initialPromptState(presetId: PromptPresetId = "sql"): PromptBuilderState {
  return { presetId, sections: { ...getPromptPreset(presetId).config }, excluded: [] };
}

export function promptBuilderReducer(state: PromptBuilderState, action: PromptBuilderAction): PromptBuilderState {
  switch (action.type) {
    case "edit":
      return { ...state, sections: { ...state.sections, [action.id]: action.text } };
    case "toggle":
      return {
        ...state,
        excluded: state.excluded.includes(action.id) ? state.excluded.filter((id) => id !== action.id) : [...state.excluded, action.id],
      };
    case "preset":
      return initialPromptState(action.presetId);
    case "reset":
      return initialPromptState(state.presetId);
  }
}
// #endregion

// #region builder-view
export interface RemovedSection {
  section: PromptSection;
  /** What the prompt no longer specifies: the preset's note while the text is unedited, else the generic purpose. */
  leftOpen: string;
}

export interface PromptBuilderView {
  config: PromptConfig;
  prompt: string;
  stats: TextStats;
  /** The sections in the prompt, for the coloured preview. */
  included: PromptSection[];
  issues: PromptIssue[];
  ablation: PromptAblation;
  removed: RemovedSection[];
  /** Components with text that would be sent, out of six. */
  includedCount: number;
}

/** Everything the UI shows, derived from state. Derived values are computed, never stored. */
export function deriveView(state: PromptBuilderState): PromptBuilderView {
  const config: PromptConfig = state.sections;
  const prompt = buildPrompt(config, state.excluded);
  const included = promptSections(config, state.excluded);
  const ablation = ablatePrompt(config, state.excluded);
  const preset = getPromptPreset(state.presetId);
  const removed = ablation.removed.map((section) => {
    const unedited = normalizeContent(preset.config[section.id]) === section.content;
    return { section, leftOpen: (unedited ? preset.ablationNotes[section.id] : undefined) ?? SECTION_PURPOSE[section.id].withoutIt };
  });
  return { config, prompt, stats: textStats(prompt), included, issues: validatePrompt(config, state.excluded), ablation, removed, includedCount: included.length };
}
// #endregion

export const PRESET_OPTIONS = PROMPT_PRESETS.map(({ id, label, description }) => ({ id, label, description }));
export { PROMPT_SECTION_IDS };
