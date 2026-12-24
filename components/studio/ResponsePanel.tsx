"use client";

import { describePath, type StudioState, type StudioView } from "@/lib/studio/studio-state";
import { DetailRow, StudioPanel } from "./ui";

const STATUS = {
  "not-run": { label: "Not run", tone: "text-muted" },
  invalid: { label: "Needs changes", tone: "text-rose-300" },
  blocked: { label: "Not sent", tone: "text-amber-300" },
} as const;

/**
 * The response area. This milestone never calls a model, so it has three honest states: not run,
 * needs changes (validation or limits), and not sent (access blocked). Token counts and latency are
 * shown as "—" because nothing was measured. The endpoint is never named.
 */
export function ResponsePanel({ state, view, headingId }: { state: StudioState; view: StudioView; headingId: string }) {
  const status = STATUS[view.status];
  const outcome = state.lastRun?.outcome;
  return (
    <StudioPanel title="Response" headingId={headingId}>
      <div className="flex flex-wrap items-center gap-2" role="status">
        <span className={`text-sm font-medium ${status.tone}`}>{status.label}</span>
        {view.stale && <span className="rounded border border-dashed border-amber-400/70 px-1.5 py-0.5 text-[11px] text-amber-300">The draft changed after this check</span>}
      </div>

      <div className="flex min-h-56 flex-col gap-2 rounded-xl border border-line bg-canvas p-4">
        {!outcome && (
          <>
            <p className="text-base text-fg">Your response will appear here.</p>
            <p className="text-sm leading-6 text-muted">Run a prompt to check the request against the model&apos;s capabilities and the server limits. No model has been called.</p>
          </>
        )}
        {outcome?.kind === "invalid" && (
          <>
            <p className="text-base text-rose-300">The request needs changes before it can be sent.</p>
            <ul className="flex flex-col gap-1 text-sm text-fg">
              {outcome.errors.map((e, i) => (
                <li key={`${e.path}-${i}`}>
                  <span className="font-medium">{describePath(e.path)}:</span> {e.message}
                </li>
              ))}
            </ul>
            <p className="text-xs text-muted">Nothing was sent. No model has been called.</p>
          </>
        )}
        {outcome?.kind === "blocked" && (
          <>
            <p className="text-base text-amber-300">{outcome.reason}</p>
            <p className="text-sm leading-6 text-muted">
              The request passed validation and the server limits. Running it needs an authorized session and the server milestone; until then nothing is sent and no model has been called.
            </p>
          </>
        )}
      </div>

      <hr className="border-line" />
      <div className="flex flex-col gap-1">
        <h3 className="text-sm font-semibold text-fg">Execution details</h3>
        <dl>
          <DetailRow label="Input tokens" value="—" />
          <DetailRow label="Output tokens" value="—" />
          <DetailRow label="Latency" value="—" />
        </dl>
        <p className="text-[11px] text-muted">Shown only when a provider reports them and the server measures them.</p>
      </div>
    </StudioPanel>
  );
}
