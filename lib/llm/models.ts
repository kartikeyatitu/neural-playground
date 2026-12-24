/**
 * The model capability registry: what each model accepts, as data. Validation, policy and the Prompt
 * Studio's settings panel all read this, so a setting a model does not support is never shown, never
 * sent, and rejected if a client sends it anyway.
 *
 * Every value was checked against Anthropic's official documentation on 2026-12-24 and re-verified on
 * 2026-12-25 for M4 (sources listed per model): both models are current, with a 1M-token context,
 * 128K output, effort low to max (default medium) and no sampling parameters under API version
 * 2026-10-21. Prices are list prices recorded for the worst-case cost calculation in the docs; they
 * are not shown as measured costs, and they must be re-verified before live execution is enabled.
 */
import { EFFORT_LEVELS, type EffortLevel } from "./contract";

// #region model-capabilities
export type ProviderId = "anthropic";
export type SamplingParameter = "temperature" | "topP" | "topK";

/** How thinking behaves. "never": always on. "at-or-below-high": may be disabled at effort high or lower. */
export type ThinkingDisable = "never" | "at-or-below-high";

export interface ModelCapabilities {
  readonly id: string;
  readonly provider: ProviderId;
  readonly displayName: string;
  /** For the Studio's model list: economy for routine experiments, balanced for harder ones. */
  readonly tier: "economy" | "balanced";
  readonly contextWindowTokens: number;
  readonly maxOutputTokens: number;
  readonly effort: { readonly levels: readonly EffortLevel[]; readonly defaultLevel: EffortLevel } | null;
  readonly thinking: { readonly mode: "adaptive"; readonly canDisable: ThinkingDisable };
  /** Sampling parameters the model accepts. Empty: sending any of them is a provider error. */
  readonly sampling: readonly SamplingParameter[];
  /** Whether a trailing assistant message (prefill) is accepted. */
  readonly assistantPrefill: boolean;
  readonly streaming: boolean;
  /** USD per million tokens. `upToPromptTokens` null means the price applies to every prompt length. */
  readonly listPrice: readonly { readonly upToPromptTokens: number | null; readonly inputPerMTok: number; readonly outputPerMTok: number }[];
  readonly verified: { readonly on: string; readonly sources: readonly string[] };
}

const DOCS = "https://platform.claude.com/docs/en";
const VERIFIED_ON = "2026-12-25";
// Under API version 2026-10-21, temperature, top_p and top_k "return a 400 error on every model".
const NO_SAMPLING: readonly SamplingParameter[] = [];

export const MODEL_REGISTRY: readonly ModelCapabilities[] = [
  {
    id: "claude-haiku-5-5",
    provider: "anthropic",
    displayName: "Claude Haiku 5.5",
    tier: "economy",
    contextWindowTokens: 1_000_000,
    maxOutputTokens: 128_000,
    effort: { levels: EFFORT_LEVELS, defaultLevel: "medium" },
    thinking: { mode: "adaptive", canDisable: "at-or-below-high" },
    sampling: NO_SAMPLING,
    assistantPrefill: false,
    streaming: true,
    listPrice: [
      { upToPromptTokens: 100_000, inputPerMTok: 0.1, outputPerMTok: 0.5 },
      { upToPromptTokens: null, inputPerMTok: 0.5, outputPerMTok: 2.5 },
    ],
    verified: { on: VERIFIED_ON, sources: [`${DOCS}/about-claude/models/overview`, `${DOCS}/about-claude/pricing`, `${DOCS}/build-with-claude/effort`, `${DOCS}/models/haiku-5-5/overview`, `${DOCS}/build-with-claude/thinking`, `${DOCS}/api/messages/create`, `${DOCS}/api/versioning`] },
  },
  {
    id: "claude-sonnet-5-6",
    provider: "anthropic",
    displayName: "Claude Sonnet 5.6",
    tier: "balanced",
    contextWindowTokens: 1_000_000,
    maxOutputTokens: 128_000,
    effort: { levels: EFFORT_LEVELS, defaultLevel: "medium" },
    thinking: { mode: "adaptive", canDisable: "never" },
    sampling: NO_SAMPLING,
    assistantPrefill: false,
    streaming: true,
    listPrice: [{ upToPromptTokens: null, inputPerMTok: 2, outputPerMTok: 10 }],
    verified: { on: VERIFIED_ON, sources: [`${DOCS}/about-claude/models/overview`, `${DOCS}/about-claude/pricing`, `${DOCS}/build-with-claude/effort`, `${DOCS}/models/sonnet-5-6/overview`, `${DOCS}/build-with-claude/thinking`, `${DOCS}/api/messages/create`, `${DOCS}/api/versioning`] },
  },
];
// #endregion

// #region model-lookup
/** The registry entry for an id, or null. Exact match: ids are case-sensitive API strings. */
export function findModel(id: string, registry: readonly ModelCapabilities[] = MODEL_REGISTRY): ModelCapabilities | null {
  return registry.find((m) => m.id === id) ?? null;
}

export interface SettingControl {
  readonly setting: "maxOutputTokens" | "effort" | SamplingParameter;
  readonly available: boolean;
  /** Why it is unavailable, in words the Studio can show next to a disabled control. */
  readonly reason: string | null;
}

/**
 * The settings the Studio should show for a model, in display order. Unsupported settings are listed
 * as unavailable with a reason, so the panel can explain instead of silently hiding them.
 */
export function settingControls(model: ModelCapabilities): SettingControl[] {
  const sampling = (["temperature", "topP", "topK"] as const).map(
    (p): SettingControl => (model.sampling.includes(p) ? { setting: p, available: true, reason: null } : { setting: p, available: false, reason: `${model.displayName} does not accept ${p}.` }),
  );
  return [
    { setting: "maxOutputTokens", available: true, reason: null },
    model.effort ? { setting: "effort", available: true, reason: null } : { setting: "effort", available: false, reason: `${model.displayName} has no effort setting.` },
    ...sampling,
  ];
}

/**
 * Worst-case list-price cost of one request, in USD: every input and output token at the highest
 * applicable tier. A calculation from list prices for budgeting, not a measurement or an invoice.
 */
export function worstCaseCostUsd(model: ModelCapabilities, maxInputTokens: number, maxOutputTokens: number): number {
  const tier = model.listPrice.find((p) => p.upToPromptTokens === null || maxInputTokens <= p.upToPromptTokens) ?? model.listPrice[model.listPrice.length - 1];
  if (!tier) return Number.NaN;
  return (maxInputTokens * tier.inputPerMTok + maxOutputTokens * tier.outputPerMTok) / 1_000_000;
}
// #endregion
