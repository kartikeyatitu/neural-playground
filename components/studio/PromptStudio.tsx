"use client";

import { useEffect, useId, useReducer, useRef, useState } from "react";
import { LiveRegion } from "@/components/experiments/prompting-techniques/ui";
import { DEFAULT_POLICY } from "@/lib/llm/policy";
import { deriveStudioView, initialStudioState, planRun, studioPolicy, studioReducer } from "@/lib/studio/studio-state";
import { createTextBatcher, sendGenerateStream } from "@/lib/studio/stream";
import { fetchExecutionStatus, sendGenerate, signIn, type Fetch, type RemoteOutcome } from "@/lib/studio/transport";
import { MessageEditor } from "./MessageEditor";
import { ModelSettings } from "./ModelSettings";
import { RequestInspector } from "./RequestInspector";
import { ResponsePanel } from "./ResponsePanel";
import { secondaryButtonClass, tabPanelProps, Tabs, type TabItem } from "./ui";

const browserFetch: Fetch = (input, init) => fetch(input, init);
/** One React update per animation frame at most, however fast deltas arrive. */
const nextFrame = (run: () => void) => {
  const handle = requestAnimationFrame(run);
  return () => cancelAnimationFrame(handle);
};

type MobileTab = "messages" | "output" | "settings";
const MOBILE_TABS: readonly TabItem<MobileTab>[] = [
  { id: "messages", label: "Messages" },
  { id: "output", label: "Output" },
  { id: "settings", label: "Settings" },
];

/**
 * The Prompt Studio, following the approved design:
 * - desktop (lg+): Messages, Response and Model settings side by side;
 * - tablet (md): two columns, with Model settings in a modal drawer;
 * - mobile: one panel at a time behind Messages / Output / Settings tabs.
 * State lives in one reducer, so switching layouts or tabs never loses the draft.
 */
export function PromptStudio() {
  const [state, dispatch] = useReducer(studioReducer, DEFAULT_POLICY.defaultModel, initialStudioState);
  // Limits the Studio checks locally for instant feedback: the server's published limits once it has
  // sent them. The server applies its full policy to every request again.
  const policy = studioPolicy(state.execution);
  const view = deriveStudioView(state, policy);
  const [mobileTab, setMobileTab] = useState<MobileTab>("messages");
  const drawer = useRef<HTMLDialogElement>(null);
  const drawerOpener = useRef<HTMLButtonElement>(null);
  const idPrefix = useId();

  // Ask the server whether execution is available. Until it says yes (and this browser is signed in),
  // Run never sends a request; the Studio never assumes access it has not been told about.
  const mounted = useRef(true);
  const refreshStatus = () =>
    fetchExecutionStatus(browserFetch).then((status) => {
      if (mounted.current) dispatch({ type: "execution", status });
    });
  useEffect(() => {
    mounted.current = true;
    void refreshStatus();
    return () => {
      mounted.current = false;
    };
  }, []);

  // The in-flight request, so Cancel (and leaving the page) can abort it.
  const inFlight = useRef<AbortController | null>(null);
  useEffect(() => () => inFlight.current?.abort(), []);

  const focusAfterRun = useRef(false);
  // After a run, if the focused control was hidden by the switch to Output (mobile), move focus to the
  // Response heading so keyboard and screen-reader users land on the outcome instead of the page body.
  useEffect(() => {
    if (!focusAfterRun.current) return;
    focusAfterRun.current = false;
    const active = document.activeElement;
    if (!(active instanceof HTMLElement) || active === document.body || active.getClientRects().length === 0) document.getElementById(`${idPrefix}-response-heading`)?.focus();
  });

  const run = () => {
    // One request at a time: a second Run while one is in flight does nothing (the button is disabled too).
    if (inFlight.current) return;
    focusAfterRun.current = true;
    const plan = planRun(state, policy);
    // The reducer gives this run the id state.nextRunId; the answer is matched to it by that id.
    const runId = state.nextRunId;
    dispatch({ type: "run", policy });
    if (plan.kind === "send") {
      const controller = new AbortController();
      inFlight.current = controller;
      // plan.body is the snapshot the run recorded: later edits to the draft cannot change what is sent.
      let request: Promise<RemoteOutcome>;
      let flush: () => void = () => undefined;
      if (plan.body.stream === true) {
        let firstAt: number | null = null;
        const batcher = createTextBatcher((text) => dispatch({ type: "delta", runId, text, atMs: firstAt ?? 0 }), nextFrame);
        flush = batcher.flush;
        request = sendGenerateStream(plan.body, browserFetch, controller.signal, () => performance.now(), {
          onText: (text, atMs) => {
            firstAt ??= atMs;
            batcher.push(text);
          },
        });
      } else {
        request = sendGenerate(plan.body, browserFetch, controller.signal, () => performance.now());
      }
      void request
        .then((outcome) => {
          // Every delta reaches the run before its outcome does.
          flush();
          dispatch({ type: "remote", runId, outcome });
          // A rejection or an unavailable server may mean the server's policy changed (a redeploy):
          // ask again, so the settings offered match it. The run keeps what it sent.
          if (outcome.kind === "rejected" || outcome.kind === "unavailable") void refreshStatus();
        })
        .finally(() => {
          inFlight.current = null;
        });
    }
    // On mobile, show the outcome where the response lives.
    setMobileTab("output");
  };
  const cancel = () => inFlight.current?.abort();
  /** Returns an error message, or null when signed in. */
  const onSignIn = async (code: string): Promise<string | null> => {
    const result = await signIn(code, browserFetch);
    if (!result.ok) return result.message;
    await refreshStatus();
    return null;
  };
  const onMobile = (tab: MobileTab) => (tab === mobileTab ? "" : "max-md:hidden");

  return (
    <div className="flex flex-col gap-4">
      <LiveRegion text={state.announcement} />

      <Tabs label="Prompt Studio panels" tabs={MOBILE_TABS} selected={mobileTab} onSelect={setMobileTab} idPrefix={idPrefix} variant="segmented" className="md:hidden" />

      <div className="hidden items-center gap-3 md:flex lg:hidden">
        <button type="button" ref={drawerOpener} onClick={() => drawer.current?.showModal()} className={secondaryButtonClass} aria-haspopup="dialog">
          Model settings
        </button>
        <span className="text-xs text-muted">
          {view.model?.displayName ?? state.model} · effort {view.effectiveEffort ?? "—"} · up to {state.maxOutputTokens || "—"} output tokens
        </span>
      </div>

      <div className="grid grid-cols-1 gap-3 md:grid-cols-2 lg:grid-cols-[minmax(0,1.85fr)_minmax(0,1.8fr)_minmax(15rem,1fr)]">
        <div {...tabPanelProps(idPrefix, "messages")} className={`flex min-w-0 flex-col [&>section]:flex-1 ${onMobile("messages")}`}>
          <MessageEditor state={state} errors={view.errors} dispatch={dispatch} onRun={run} onCancel={cancel} running={view.running} onReset={() => dispatch({ type: "reset" })} headingId={`${idPrefix}-messages-heading`} />
        </div>
        <div {...tabPanelProps(idPrefix, "output")} className={`flex min-w-0 flex-col [&>section]:flex-1 ${onMobile("output")}`}>
          <ResponsePanel state={state} view={view} headingId={`${idPrefix}-response-heading`} onSignIn={onSignIn} onCancel={cancel} />
        </div>
        <div {...tabPanelProps(idPrefix, "settings")} className={`flex min-w-0 flex-col md:max-lg:hidden [&>section]:flex-1 ${onMobile("settings")}`}>
          <ModelSettings state={state} view={view} policy={policy} errors={view.errors} dispatch={dispatch} headingId={`${idPrefix}-settings-heading`} />
        </div>
      </div>

      <div className={onMobile("output")}>
        <RequestInspector state={state} view={view} policy={policy} />
      </div>

      {/* Tablet drawer. A native modal dialog keeps focus inside and closes on Escape; onClose returns focus to the button explicitly. */}
      <dialog
        ref={drawer}
        aria-label="Model settings"
        onClose={() => drawerOpener.current?.focus()}
        className="m-0 ml-auto h-dvh max-h-dvh w-96 max-w-[90vw] border-0 border-l border-line bg-sidebar p-4 text-fg backdrop:bg-black/60"
        onClick={(e) => {
          if (e.target === e.currentTarget) drawer.current?.close();
        }}
      >
        <div className="flex flex-col gap-3">
          <div className="flex justify-end">
            <button type="button" onClick={() => drawer.current?.close()} className={secondaryButtonClass}>
              Close
            </button>
          </div>
          <ModelSettings state={state} view={view} policy={policy} errors={view.errors} dispatch={dispatch} headingId={`${idPrefix}-drawer-heading`} />
        </div>
      </dialog>
    </div>
  );
}
