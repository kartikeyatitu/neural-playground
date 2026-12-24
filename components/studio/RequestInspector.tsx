"use client";

import { useId, useState } from "react";
import { CopyButton } from "@/components/implement/shared/CopyButton";
import type { RequestPolicy } from "@/lib/llm/policy";
import { STATUS_LABELS, type StudioState, type StudioView } from "@/lib/studio/studio-state";
import { DetailRow, tabPanelProps, Tabs, type TabItem } from "./ui";

type InspectorTab = "request" | "response" | "details";
const TABS: readonly TabItem<InspectorTab>[] = [
  { id: "request", label: "Request JSON" },
  { id: "response", label: "Response JSON" },
  { id: "details", label: "Execution details" },
];

const fmt = (n: number) => n.toLocaleString("en-US");

/**
 * Request and response inspection, kept separate as the design requires. The request JSON is the
 * exact provider-neutral body the Studio would send: no headers, keys or cookies appear in it.
 */
export function RequestInspector({ state, view, policy }: { state: StudioState; view: StudioView; policy: RequestPolicy }) {
  const [tab, setTab] = useState<InspectorTab>("request");
  const idPrefix = useId();
  return (
    <section aria-label="Request inspector" className="flex min-w-0 flex-col gap-3 rounded-2xl border border-line bg-content p-4 sm:p-5">
      <Tabs label="Request inspector" tabs={TABS} selected={tab} onSelect={setTab} idPrefix={idPrefix} className="overflow-x-auto" />
      <div {...tabPanelProps(idPrefix, tab)} tabIndex={0} className="min-w-0 focus-visible:outline-2 focus-visible:outline-accent">
        {tab === "request" && (
          <div className="flex flex-col gap-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="text-xs text-muted">Provider-neutral request preview · not sent · no headers or credentials</p>
              {/* Sized from outside: CopyButton is shown verbatim in an Implement lesson, so its source stays unchanged. */}
              <span className="inline-flex [&>button]:min-h-10 [&>button]:px-3">
                <CopyButton text={view.requestJson} label="Copy request JSON" />
              </span>
            </div>
            <pre className="max-h-80 overflow-auto rounded-lg bg-canvas p-3 font-mono text-[12.5px] leading-5 whitespace-pre-wrap break-words text-fg">{view.requestJson}</pre>
          </div>
        )}
        {tab === "response" &&
          (state.lastRun?.outcome.kind === "completed" ? (
            <pre className="max-h-80 overflow-auto rounded-lg bg-canvas p-3 font-mono text-[12.5px] leading-5 whitespace-pre-wrap break-words text-fg">{JSON.stringify(state.lastRun.outcome.response, null, 2)}</pre>
          ) : (
            <div className="flex flex-col gap-1 rounded-lg bg-canvas p-3">
              <p className="text-sm text-fg">No response.</p>
              <p className="text-xs text-muted">No model has been called, so there is no response body to inspect.</p>
            </div>
          ))}
        {tab === "details" && (
          <dl className="rounded-lg bg-canvas p-3">
            <DetailRow label="Status" value={STATUS_LABELS[view.status]} />
            <DetailRow label="Provider" value="Anthropic" />
            <DetailRow label="Model" value={view.model ? `${view.model.displayName} (${view.model.id})` : state.model} />
            <DetailRow label="Effort" value={view.effectiveEffort ?? "—"} {...(state.effort === null && view.effectiveEffort ? { note: "Model default" } : {})} />
            <DetailRow label="Input characters" value={`${fmt(view.inputCharacters)} of ${fmt(policy.maxInputCharacters)}`} note="Unicode code points, not tokens" />
            <DetailRow label="Input tokens" value="—" note="Reported by the provider after a run" />
            <DetailRow label="Output tokens" value="—" note="Reported by the provider after a run" />
            <DetailRow label="Latency" value="—" note="Measured by the server after a run" />
          </dl>
        )}
      </div>
    </section>
  );
}
