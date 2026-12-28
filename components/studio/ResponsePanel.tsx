"use client";

import { useId, useState, type FormEvent } from "react";
import { CopyButton } from "@/components/implement/shared/CopyButton";
import { describePath, STATUS_LABELS, STOP_REASON_LABELS, type ResponseStatus, type StudioState, type StudioView } from "@/lib/studio/studio-state";
import { controlClass, DetailRow, primaryButtonClass, secondaryButtonClass, StudioPanel } from "./ui";

const TONES: Readonly<Record<ResponseStatus, string>> = {
  ready: "text-emerald-300",
  "execution-unavailable": "text-muted",
  invalid: "text-rose-300",
  blocked: "text-amber-300",
  waiting: "text-blue-300",
  generating: "text-blue-300",
  "access-required": "text-amber-300",
  completed: "text-emerald-300",
  rejected: "text-rose-300",
  "rate-limited": "text-amber-300",
  cancelled: "text-muted",
  "timed-out": "text-amber-300",
  "provider-unavailable": "text-rose-300",
  unavailable: "text-rose-300",
  interrupted: "text-rose-300",
};

const fmt = (n: number | null) => (n === null ? "—" : n.toLocaleString("en-US"));
const retryText = (seconds: number | null) => (seconds === null ? "Try again shortly." : `Try again in ${seconds} ${seconds === 1 ? "second" : "seconds"}.`);

/** Exchanges an access code for a session. The code lives only in this input; it is never stored. */
function SignInForm({ onSignIn }: { onSignIn: (code: string) => Promise<string | null> }) {
  const id = useId();
  const [code, setCode] = useState("");
  const [message, setMessage] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const submit = async (event: FormEvent) => {
    event.preventDefault();
    setBusy(true);
    const error = await onSignIn(code);
    setBusy(false);
    setMessage(error);
    if (error === null) setCode("");
  };
  return (
    <form onSubmit={(e) => void submit(e)} className="flex flex-col gap-2">
      <label htmlFor={`${id}-code`} className="text-xs font-medium text-muted">
        Access code
      </label>
      <input id={`${id}-code`} type="password" autoComplete="off" value={code} onChange={(e) => setCode(e.target.value)} aria-invalid={message !== null} aria-describedby={message ? `${id}-error` : undefined} className={controlClass} />
      {message && (
        <p id={`${id}-error`} className="text-xs text-rose-300">
          {message}
        </p>
      )}
      <button type="submit" disabled={busy || code.trim() === ""} className={primaryButtonClass}>
        {busy ? "Signing in…" : "Sign in"}
      </button>
    </form>
  );
}

/**
 * Text from a stream that did not complete: shown as it arrived, and labelled as partial so it is never
 * mistaken for a complete answer.
 */
function PartialText({ text }: { text: string }) {
  return (
    <div className="flex flex-col gap-1 rounded-lg border border-dashed border-amber-400/70 p-3">
      <p className="text-xs text-amber-300">Partial response: the stream ended before the answer was complete. This is not the full answer.</p>
      <pre className="font-mono text-[12.5px] leading-5 whitespace-pre-wrap break-words text-fg">{text}</pre>
    </div>
  );
}

/**
 * The response area. It shows only what the server returned: the model's text as plain text (React
 * escapes it; no Markdown or HTML is interpreted), and the provider's reported usage next to the
 * server's measured duration. When execution is unavailable nothing is invented: a run ends in
 * "Not sent" without any request. A streamed answer grows in place; the status line announces the
 * state changes, never each piece of text.
 */
export function ResponsePanel({ state, view, headingId, onSignIn, onCancel }: { state: StudioState; view: StudioView; headingId: string; onSignIn: (code: string) => Promise<string | null>; onCancel: () => void }) {
  const outcome = state.lastRun?.outcome;
  const completed = outcome?.kind === "completed" ? outcome : null;
  const usage = completed?.response.usage;
  const modelName = view.model?.displayName ?? state.model;
  return (
    <StudioPanel title="Response" headingId={headingId}>
      <div className="flex flex-wrap items-center gap-2" role="status">
        <span className={`text-sm font-medium ${TONES[view.status]}`}>{STATUS_LABELS[view.status]}</span>
        {view.stale && outcome?.kind !== "generating" && <span className="rounded border border-dashed border-amber-400/70 px-1.5 py-0.5 text-[11px] text-amber-300">The draft changed after this run</span>}
      </div>

      <div className="flex min-h-56 flex-col gap-2 rounded-xl border border-line bg-canvas p-4">
        {!outcome && view.status === "execution-unavailable" && (
          <>
            <p className="text-base text-fg">Your response will appear here.</p>
            <p className="text-sm leading-6 text-muted">Model execution is not available on this deployment. Run still checks the request against the model&apos;s capabilities and the server limits; nothing is sent and no model is called.</p>
          </>
        )}
        {!outcome && view.status === "ready" && (
          <>
            <p className="text-base text-fg">Ready to run.</p>
            <p className="text-sm leading-6 text-muted">Run sends this request to {modelName}. It is a real model call: the provider reports its token usage, and usage is billed to this deployment&apos;s provider account.</p>
          </>
        )}
        {!outcome && view.status === "access-required" && (
          <>
            <p className="text-base text-amber-300">Sign in with an access code to run prompts.</p>
            <SignInForm onSignIn={onSignIn} />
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
            <p className="text-sm leading-6 text-muted">The request passed validation and the server limits. Running it needs model execution to be enabled on the server; until then nothing is sent and no model has been called.</p>
          </>
        )}
        {outcome?.kind === "generating" && view.streamed !== null && (
          <>
            <p className="text-base text-blue-300">{view.streamed.text === "" ? `Waiting for the first text from ${modelName}…` : `Receiving text from ${modelName}…`}</p>
            {view.streamed.text === "" ? (
              <p className="text-sm leading-6 text-muted">The server has checked the request again and opened the stream. Text appears here as the model writes it; thinking is not shown.</p>
            ) : (
              <pre aria-busy="true" className="font-mono text-[12.5px] leading-5 whitespace-pre-wrap break-words text-fg">
                {view.streamed.text}
              </pre>
            )}
            <p className="text-xs leading-5 text-muted">Cancel stops the stream and asks the provider to stop. Work the provider has already done may still be counted and billed.</p>
            <button type="button" onClick={onCancel} className={`${secondaryButtonClass} self-start`}>
              Cancel request
            </button>
          </>
        )}
        {outcome?.kind === "generating" && view.streamed === null && (
          <>
            <p className="text-base text-blue-300">Generating with {modelName}…</p>
            <p className="text-sm leading-6 text-muted">The server checks the request again, then waits for the model&apos;s complete answer (streaming is off).</p>
            <p className="text-xs leading-5 text-muted">Cancel stops waiting and asks the provider to stop. Work the provider has already done may still be counted and billed.</p>
            {/* Also here, not only next to Run: on phones the Output tab is showing while the request runs. */}
            <button type="button" onClick={onCancel} className={`${secondaryButtonClass} self-start`}>
              Cancel request
            </button>
          </>
        )}
        {outcome?.kind === "access-required" && (
          <>
            <p className="text-base text-amber-300">{outcome.message}</p>
            <SignInForm onSignIn={onSignIn} />
          </>
        )}
        {outcome?.kind === "rejected" && (
          <>
            <p className="text-base text-rose-300">The server rejected the request.</p>
            <p className="text-sm text-fg">{outcome.message}</p>
            {outcome.fields.length > 0 && (
              <ul className="flex flex-col gap-1 text-sm text-fg">
                {outcome.fields.map((e, i) => (
                  <li key={`${e.path}-${i}`}>
                    <span className="font-medium">{describePath(e.path)}:</span> {e.message}
                  </li>
                ))}
              </ul>
            )}
          </>
        )}
        {outcome?.kind === "rate-limited" && (
          <>
            <p className="text-base text-amber-300">{outcome.source === "provider" ? "The model provider is limiting requests." : "This server's request limit was reached."}</p>
            <p className="text-sm text-fg">{outcome.message}</p>
            <p className="text-sm text-muted">{retryText(outcome.retryAfterSeconds)}</p>
          </>
        )}
        {outcome?.kind === "cancelled" && (
          <>
            <p className="text-base text-fg">The request was cancelled.</p>
            <p className="text-sm leading-6 text-muted">{view.streamed?.partial ? "The stream stopped. The text below is what arrived before." : "No response was received."} If the provider had already started, it may still count the work it did.</p>
          </>
        )}
        {outcome?.kind === "timed-out" && (
          <>
            <p className="text-base text-amber-300">The request timed out.</p>
            <p className="text-sm text-fg">{outcome.message}</p>
            <p className="text-sm text-muted">Try a shorter prompt or a lower output-token limit, then run again.</p>
          </>
        )}
        {outcome?.kind === "provider-unavailable" && (
          <>
            <p className="text-base text-rose-300">The model provider could not complete the request.</p>
            <p className="text-sm text-fg">{outcome.message}</p>
            <p className="text-sm text-muted">{outcome.retryable ? "This is usually temporary. Try again shortly." : "Trying again will not help; the deployment needs attention."}</p>
          </>
        )}
        {outcome?.kind === "unavailable" && (
          <>
            <p className="text-base text-rose-300">Request could not complete.</p>
            <p className="text-sm text-muted">{outcome.message}</p>
          </>
        )}
        {outcome?.kind === "interrupted" && (
          <>
            <p className="text-base text-rose-300">The stream was interrupted.</p>
            <p className="text-sm text-muted">{outcome.message} Nothing is retried automatically.</p>
          </>
        )}
        {view.streamed?.partial && <PartialText text={view.streamed.text} />}
        {completed && (
          <>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="text-xs text-muted">
                Model response from <span className="font-mono text-fg">{completed.response.model}</span>
              </p>
              <span className="inline-flex [&>button]:min-h-10 [&>button]:px-3">
                <CopyButton text={completed.response.text} label="Copy response" />
              </span>
            </div>
            {completed.response.text === "" ? (
              <p className="text-sm text-muted">The model returned no text. {completed.response.stopReason === "max-tokens" ? "It reached the output-token limit first; thinking counts toward that limit." : ""}</p>
            ) : (
              <pre className="font-mono text-[12.5px] leading-5 whitespace-pre-wrap break-words text-fg">{completed.response.text}</pre>
            )}
          </>
        )}
      </div>

      <hr className="border-line" />
      <div className="flex flex-col gap-1">
        <h3 className="text-sm font-semibold text-fg">Execution details</h3>
        <dl>
          <DetailRow label="Stop reason" value={completed ? STOP_REASON_LABELS[completed.response.stopReason] : "—"} />
          <DetailRow label="Input tokens" value={fmt(usage?.inputTokens ?? null)} {...(usage?.cacheReadInputTokens != null || usage?.cacheWriteInputTokens != null ? { note: `Cache: ${fmt(usage.cacheReadInputTokens)} read, ${fmt(usage.cacheWriteInputTokens)} written` } : {})} />
          <DetailRow label="Output tokens" value={fmt(usage?.outputTokens ?? null)} {...(completed ? { note: "Includes the model's thinking" } : {})} />
          <DetailRow label="Duration" value={completed?.response.timing.totalMs == null ? "—" : `${fmt(completed.response.timing.totalMs)} ms`} {...(completed ? { note: `Measured on the server; ${fmt(completed.clientMs)} ms in your browser` } : {})} />
          {view.streamed !== null && (
            <DetailRow
              label="First text"
              value={completed?.response.timing.timeToFirstTextMs == null ? "—" : `${fmt(completed.response.timing.timeToFirstTextMs)} ms`}
              note={`Measured on the server, to the first text delta (not the first token)${view.streamed.firstTextMs === null ? "" : `; ${fmt(view.streamed.firstTextMs)} ms in your browser`}`}
            />
          )}
        </dl>
        <p className="text-[11px] text-muted">Token counts are reported by the provider; durations are measured. Nothing here is estimated.</p>
      </div>
    </StudioPanel>
  );
}
