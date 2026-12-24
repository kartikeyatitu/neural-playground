"use client";

import { useEffect, useId, useReducer, useRef, useState } from "react";
import { LiveRegion } from "@/components/experiments/prompting-techniques/ui";
import { DEFAULT_POLICY } from "@/lib/llm/policy";
import { deriveStudioView, initialStudioState, studioReducer } from "@/lib/studio/studio-state";
import { MessageEditor } from "./MessageEditor";
import { ModelSettings } from "./ModelSettings";
import { RequestInspector } from "./RequestInspector";
import { ResponsePanel } from "./ResponsePanel";
import { secondaryButtonClass, tabPanelProps, Tabs, type TabItem } from "./ui";

/** The policy the Studio checks against. Execution is off, so no run reaches a model. */
const POLICY = DEFAULT_POLICY;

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
  const [state, dispatch] = useReducer(studioReducer, POLICY.defaultModel, initialStudioState);
  const view = deriveStudioView(state, POLICY);
  const [mobileTab, setMobileTab] = useState<MobileTab>("messages");
  const drawer = useRef<HTMLDialogElement>(null);
  const drawerOpener = useRef<HTMLButtonElement>(null);
  const idPrefix = useId();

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
    focusAfterRun.current = true;
    dispatch({ type: "run", policy: POLICY });
    // On mobile, show the outcome where the response lives.
    setMobileTab("output");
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
          <MessageEditor state={state} errors={view.errors} dispatch={dispatch} onRun={run} onReset={() => dispatch({ type: "reset", defaultModel: POLICY.defaultModel })} headingId={`${idPrefix}-messages-heading`} />
        </div>
        <div {...tabPanelProps(idPrefix, "output")} className={`flex min-w-0 flex-col [&>section]:flex-1 ${onMobile("output")}`}>
          <ResponsePanel state={state} view={view} headingId={`${idPrefix}-response-heading`} />
        </div>
        <div {...tabPanelProps(idPrefix, "settings")} className={`flex min-w-0 flex-col md:max-lg:hidden [&>section]:flex-1 ${onMobile("settings")}`}>
          <ModelSettings state={state} view={view} policy={POLICY} errors={view.errors} dispatch={dispatch} headingId={`${idPrefix}-settings-heading`} />
        </div>
      </div>

      <div className={onMobile("output")}>
        <RequestInspector state={state} view={view} policy={POLICY} />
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
          <ModelSettings state={state} view={view} policy={POLICY} errors={view.errors} dispatch={dispatch} headingId={`${idPrefix}-drawer-heading`} />
        </div>
      </dialog>
    </div>
  );
}
