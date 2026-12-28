"use client";

import { useId, useState } from "react";
import { CopyButton } from "@/components/implement/shared/CopyButton";
import type { RequestPolicy } from "@/lib/llm/policy";
import { STATUS_LABELS, STOP_REASON_LABELS, type StudioState, type StudioView } from "@/lib/studio/studio-state";
import { DetailRow, tabPanelProps, Tabs, type TabItem } from "./ui";

type InspectorTab = "draft" | "submitted" | "response" | "details";
const TABS: readonly TabItem<InspectorTab>[] = [
  { id: "draft", label: "Draft request" },
  { id: "submitted", label: "Submitted request" },
  { id: "response", label: "Response JSON" },
  { id: "details", label: "Execution details" },
];

const fmt = (n: number | null) => (n === null ? "—" : n.toLocaleString("en-US"));
const preClass = "max-h-80 overflow-auto rounded-lg bg-canvas p-3 font-mono text-[12.5px] leading-5 whitespace-pre-wrap break-words text-fg";

function JsonBlock({ caption, json, copyLabel }: { caption: string; json: string; copyLabel: string }) {
  return (
    <div className="flex flex-col gap-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-xs text-muted">{caption}</p>
        {/* Sized from outside: CopyButton is shown verbatim in an Implement lesson, so its source stays unchanged. */}
        <span className="inline-flex [&>button]:min-h-10 [&>button]:px-3">
          <CopyButton text={json} label={copyLabel} />
        </span>
      </div>
      <pre className={preClass}>{json}</pre>
    </div>
  );
}

function Empty({ title, note }: { title: string; note: string }) {
  return (
    <div className="flex flex-col gap-1 rounded-lg bg-canvas p-3">
      <p className="text-sm text-fg">{title}</p>
      <p className="text-xs text-muted">{note}</p>
    </div>
  );
}

/**
 * Inspection kept in four separate views: the current draft, the exact request the last run sent,
 * the normalized response, and the execution details. Only provider-neutral application JSON appears
 * here: no HTTP headers, cookies, access codes or provider credentials ever reach the browser.
 */
export function RequestInspector({ state, view, policy }: { state: StudioState; view: StudioView; policy: RequestPolicy }) {
  const [tab, setTab] = useState<InspectorTab>("draft");
  const idPrefix = useId();
  const completed = state.lastRun?.outcome.kind === "completed" ? state.lastRun.outcome : null;
  return (
    <section aria-label="Request inspector" className="flex min-w-0 flex-col gap-3 rounded-2xl border border-line bg-content p-4 sm:p-5">
      <Tabs label="Request inspector" tabs={TABS} selected={tab} onSelect={setTab} idPrefix={idPrefix} className="overflow-x-auto" />
      <div {...tabPanelProps(idPrefix, tab)} tabIndex={0} className="min-w-0 focus-visible:outline-2 focus-visible:outline-accent">
        {tab === "draft" && <JsonBlock caption="Current draft · provider-neutral · no headers or credentials" json={view.requestJson} copyLabel="Copy draft request JSON" />}
        {tab === "submitted" &&
          (view.submittedJson === null ? (
            <Empty title="Nothing submitted yet." note="A run that reaches the server records the exact request it sent here." />
          ) : (
            <JsonBlock caption={view.stale ? "Exactly what the last run sent · the draft has changed since" : "Exactly what the last run sent · matches the draft"} json={view.submittedJson} copyLabel="Copy submitted request JSON" />
          ))}
        {tab === "response" &&
          (completed ? (
            <JsonBlock caption="Normalized application response · provider-neutral" json={JSON.stringify(completed.response, null, 2)} copyLabel="Copy response JSON" />
          ) : (
            <Empty title="No response." note="A response appears here only after a completed run; nothing is shown in its place." />
          ))}
        {tab === "details" && (
          <dl className="rounded-lg bg-canvas p-3">
            <DetailRow label="Status" value={STATUS_LABELS[view.status]} />
            <DetailRow label="Provider" value="Anthropic" />
            <DetailRow label="Model" value={view.model ? `${view.model.displayName} (${view.model.id})` : state.model} {...(completed ? { note: `Answered by ${completed.response.model}` } : {})} />
            <DetailRow label="Effort" value={view.effectiveEffort ?? "—"} {...(state.effort === null && view.effectiveEffort ? { note: "Model default" } : {})} />
            <DetailRow label="Input characters" value={`${fmt(view.inputCharacters)} of ${fmt(policy.maxInputCharacters)}`} note="Unicode code points, not tokens" />
            <DetailRow label="Stop reason" value={completed ? STOP_REASON_LABELS[completed.response.stopReason] : "—"} />
            <DetailRow label="Input tokens" value={fmt(completed?.response.usage.inputTokens ?? null)} note="Reported by the provider" />
            <DetailRow label="Output tokens" value={fmt(completed?.response.usage.outputTokens ?? null)} note="Reported by the provider" />
            <DetailRow label="Streaming" value={state.lastRun?.stream ? "On" : state.lastRun ? "Off" : state.stream ? "On" : "Off"} note={state.lastRun ? "For the last run" : "For the draft"} />
            <DetailRow label="Server duration" value={completed?.response.timing.totalMs == null ? "—" : `${fmt(completed.response.timing.totalMs)} ms`} note="Measured around the provider call" />
            <DetailRow label="Browser duration" value={completed ? `${fmt(completed.clientMs)} ms` : "—"} note="Measured in this browser, network included" />
            {view.streamed !== null && (
              <>
                <DetailRow label="First text, server" value={completed?.response.timing.timeToFirstTextMs == null ? "—" : `${fmt(completed.response.timing.timeToFirstTextMs)} ms`} note="From the provider call to the first text delta; not token timing" />
                <DetailRow label="First text, browser" value={view.streamed.firstTextMs === null ? "—" : `${fmt(view.streamed.firstTextMs)} ms`} note="From sending the request to the first text shown here" />
                <DetailRow label="Response" value={view.streamed.partial ? "Partial" : completed ? "Complete" : "—"} note={view.streamed.partial ? "The stream ended before the answer was complete" : "Usage is the provider's final report"} />
              </>
            )}
            <DetailRow label="Provider request id" value={completed?.response.providerRequestId ?? "—"} note="For support; not a secret" />
          </dl>
        )}
      </div>
    </section>
  );
}
