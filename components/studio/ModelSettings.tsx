"use client";

import { useId } from "react";
import { EFFORT_LEVELS, type EffortLevel, type LlmFieldError } from "@/lib/llm/contract";
import { findModel } from "@/lib/llm/models";
import type { RequestPolicy } from "@/lib/llm/policy";
import type { StudioAction, StudioState, StudioView } from "@/lib/studio/studio-state";
import { controlClass, StudioPanel } from "./ui";

const SAMPLING_LABELS: Readonly<Record<string, string>> = { temperature: "temperature", topP: "top P", topK: "top K" };
/** "a", "a or b", "a, b or c". */
const listNames = (names: readonly string[]) => (names.length < 2 ? (names[0] ?? "") : `${names.slice(0, -1).join(", ")} or ${names[names.length - 1] ?? ""}`);

function Help({ id, children, tone = "muted" }: { id?: string; children: string; tone?: "muted" | "error" }) {
  return (
    <p id={id} className={`text-[11px] leading-4 ${tone === "error" ? "text-rose-300" : "text-muted"}`}>
      {children}
    </p>
  );
}

/**
 * Model settings rendered from the capability registry and the policy: once the server has published
 * its limits, only the models it allows, only the effort levels both the model and the server allow,
 * and its output cap; before that (execution unavailable), the Studio's default policy. Sampling
 * parameters are shown as unavailable with the registry's reason. Nothing here can put an unsupported
 * setting into the request, and the server checks every request again.
 */
export function ModelSettings({ state, view, policy, errors, dispatch, headingId, className = "" }: { state: StudioState; view: StudioView; policy: RequestPolicy; errors: readonly LlmFieldError[]; dispatch: (a: StudioAction) => void; headingId: string; className?: string }) {
  const id = useId();
  const model = view.model;
  const maxErrors = errors.filter((e) => e.path === "settings.maxOutputTokens");
  const effortErrors = errors.filter((e) => e.path === "settings.effort");
  const unsupported = view.controls.filter((c) => (c.setting === "temperature" || c.setting === "topP" || c.setting === "topK") && !c.available);
  const levels = model?.effort?.levels ?? [];
  const fromServer = view.limitsSource === "server";

  return (
    <StudioPanel title="Model settings" headingId={headingId} className={className}>
      {view.settingsNotice && (
        // Visible, not only announced: settings changed to fit the server are never changed silently.
        <p className="rounded-lg border border-dashed border-amber-400/70 px-3 py-2 text-xs leading-5 text-amber-300">{view.settingsNotice}</p>
      )}

      <div className="flex flex-col gap-1.5">
        <span id={`${id}-provider-label`} className="text-xs font-medium text-muted">
          Provider
        </span>
        <p aria-labelledby={`${id}-provider-label`} className="flex min-h-10 items-center rounded-lg border border-line bg-canvas px-3 text-sm text-fg">
          Anthropic
        </p>
        <Help>The only provider adapter so far; requests stay provider-neutral.</Help>
      </div>

      <div className="flex flex-col gap-1.5">
        <label htmlFor={`${id}-model`} className="text-xs font-medium text-muted">
          Model
        </label>
        <select id={`${id}-model`} value={state.model} onChange={(e) => dispatch({ type: "model", model: e.target.value })} className={controlClass}>
          {policy.allowedModels.map((modelId) => {
            const m = findModel(modelId);
            return (
              <option key={modelId} value={modelId}>
                {m ? m.displayName : modelId}
              </option>
            );
          })}
        </select>
        <Help>{`${model ? (model.tier === "economy" ? "Economy tier, recommended for routine experiments. " : "Balanced tier, for harder tasks; costs more per token. ") : ""}${fromServer ? `${policy.allowedModels.length === 1 ? "The only model" : "Models"} this server allows` : "Studio defaults while execution is unavailable; a server may allow fewer"}. Capabilities verified ${model?.verified.on ?? "—"}.`}</Help>
      </div>

      <hr className="border-line" />

      {model?.effort ? (
        <div className="flex flex-col gap-1.5">
          <label htmlFor={`${id}-effort`} className="text-xs font-medium text-muted">
            Effort
          </label>
          <select
            id={`${id}-effort`}
            value={state.effort ?? ""}
            onChange={(e) => {
              const level = EFFORT_LEVELS.find((l) => l === e.target.value);
              dispatch({ type: "effort", effort: level ?? null });
            }}
            aria-invalid={effortErrors.length > 0}
            aria-describedby={`${id}-effort-help`}
            className={controlClass}
          >
            {view.offerModelDefault && <option value="">Model default ({model.effort.defaultLevel})</option>}
            {view.effortOptions.map((level: EffortLevel) => (
              <option key={level} value={level}>
                {level}
              </option>
            ))}
          </select>
          <Help id={`${id}-effort-help`} tone={effortErrors.length ? "error" : "muted"}>
            {effortErrors.length ? (effortErrors[0]?.message ?? "") : `${model.displayName} supports ${levels.join(", ")}; ${fromServer ? "this server allows" : "the Studio offers"} ${view.effortOptions.join(", ")}.`}
          </Help>
        </div>
      ) : (
        <Help>{`${model?.displayName ?? "This model"} has no effort setting.`}</Help>
      )}

      <div className="flex flex-col gap-1.5">
        <label htmlFor={`${id}-max`} className="text-xs font-medium text-muted">
          Maximum output tokens
        </label>
        <input
          id={`${id}-max`}
          type="text"
          inputMode="numeric"
          value={state.maxOutputTokens}
          onChange={(e) => dispatch({ type: "maxOutputTokens", value: e.target.value })}
          aria-invalid={maxErrors.length > 0}
          aria-describedby={`${id}-max-help`}
          className={controlClass}
        />
        <Help id={`${id}-max-help`} tone={maxErrors.length ? "error" : "muted"}>
          {maxErrors.length ? maxErrors.map((e) => e.message).join(" ") : `${fromServer ? "Set by this server" : "Studio default limit"}: at most ${view.maxOutputCap.toLocaleString("en-US")}.`}
        </Help>
      </div>

      {unsupported.length > 0 && (
        <div className="flex flex-col gap-1.5">
          {/* The design's Temperature field, shown unavailable: sampling parameters follow the registry. */}
          <label htmlFor={`${id}-temperature`} className="text-xs font-medium text-muted">
            Temperature
          </label>
          <input id={`${id}-temperature`} type="text" disabled value="" placeholder="Not supported" aria-describedby={`${id}-sampling-help`} className={controlClass} />
          <Help id={`${id}-sampling-help`}>{`${model?.displayName ?? "This model"} does not accept ${listNames(unsupported.map((c) => SAMPLING_LABELS[c.setting] ?? c.setting))}, so they are never sent.`}</Help>
        </div>
      )}

      <div className="flex flex-col gap-1.5">
        <label htmlFor={`${id}-stream`} className="text-xs font-medium text-muted">
          Streaming
        </label>
        <select
          id={`${id}-stream`}
          disabled={!view.streamControl.available}
          value={state.stream && view.streamControl.available ? "on" : "off"}
          onChange={(e) => dispatch({ type: "stream", on: e.target.value === "on" })}
          aria-describedby={`${id}-stream-help`}
          className={controlClass}
        >
          <option value="off">Off</option>
          <option value="on">On</option>
        </select>
        <Help id={`${id}-stream-help`}>{view.streamControl.available ? "On: text appears as the model writes it (Server-Sent Events). Off: the complete answer arrives at once." : view.streamControl.reason}</Help>
      </div>
    </StudioPanel>
  );
}
