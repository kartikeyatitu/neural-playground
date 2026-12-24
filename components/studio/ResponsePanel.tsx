"use client";

import { useId, useState, type FormEvent } from "react";
import { describePath, STATUS_LABELS, type ResponseStatus, type StudioState, type StudioView } from "@/lib/studio/studio-state";
import { controlClass, DetailRow, primaryButtonClass, StudioPanel } from "./ui";

const TONES: Readonly<Record<ResponseStatus, string>> = {
  "not-run": "text-muted",
  invalid: "text-rose-300",
  blocked: "text-amber-300",
  submitting: "text-blue-300",
  "access-required": "text-amber-300",
  completed: "text-emerald-300",
  rejected: "text-rose-300",
  "rate-limited": "text-amber-300",
  cancelled: "text-muted",
  unavailable: "text-rose-300",
};

const fmt = (n: number | null) => (n === null ? "—" : n.toLocaleString("en-US"));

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
 * The response area. In production during M3 the server reports execution as unavailable, so a run
 * ends in "Not sent" without any request. The other states appear only when the server allows
 * execution; no state shows invented output, tokens or latency.
 */
export function ResponsePanel({ state, view, headingId, onSignIn }: { state: StudioState; view: StudioView; headingId: string; onSignIn: (code: string) => Promise<string | null> }) {
  const outcome = state.lastRun?.outcome;
  const completed = outcome?.kind === "completed" ? outcome : null;
  return (
    <StudioPanel title="Response" headingId={headingId}>
      <div className="flex flex-wrap items-center gap-2" role="status">
        <span className={`text-sm font-medium ${TONES[view.status]}`}>{STATUS_LABELS[view.status]}</span>
        {view.stale && outcome?.kind !== "submitting" && <span className="rounded border border-dashed border-amber-400/70 px-1.5 py-0.5 text-[11px] text-amber-300">The draft changed after this check</span>}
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
            <p className="text-sm leading-6 text-muted">The request passed validation and the server limits. Running it needs model execution to be enabled on the server; until then nothing is sent and no model has been called.</p>
          </>
        )}
        {outcome?.kind === "submitting" && <p className="text-sm text-muted">Sending the request. Cancel stops it.</p>}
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
            <p className="text-base text-amber-300">{outcome.message}</p>
            <p className="text-sm text-muted">{outcome.retryAfterSeconds === null ? "Try again shortly." : `Try again in ${outcome.retryAfterSeconds} seconds.`}</p>
          </>
        )}
        {outcome?.kind === "cancelled" && <p className="text-sm text-muted">The request was cancelled. Nothing was received.</p>}
        {outcome?.kind === "unavailable" && (
          <>
            <p className="text-base text-rose-300">Request could not complete.</p>
            <p className="text-sm text-muted">{outcome.message}</p>
          </>
        )}
        {completed && (
          <>
            <p className="text-xs text-muted">Model response from {completed.response.model}</p>
            <pre className="font-mono text-[12.5px] leading-5 whitespace-pre-wrap break-words text-fg">{completed.response.text}</pre>
          </>
        )}
      </div>

      <hr className="border-line" />
      <div className="flex flex-col gap-1">
        <h3 className="text-sm font-semibold text-fg">Execution details</h3>
        <dl>
          <DetailRow label="Input tokens" value={fmt(completed?.response.usage.inputTokens ?? null)} />
          <DetailRow label="Output tokens" value={fmt(completed?.response.usage.outputTokens ?? null)} />
          <DetailRow label="Latency" value={completed?.response.timing.totalMs == null ? "—" : `${fmt(completed.response.timing.totalMs)} ms`} {...(completed ? { note: `Measured on the server; ${fmt(completed.clientMs)} ms in your browser` } : {})} />
        </dl>
        <p className="text-[11px] text-muted">Shown only when a provider reports them and the server measures them.</p>
      </div>
    </StudioPanel>
  );
}
