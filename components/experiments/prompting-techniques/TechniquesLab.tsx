"use client";

import dynamic from "next/dynamic";
import { useReducer } from "react";
import { chainingReducer, CHAINING_PARTS, initialChainingState } from "@/lib/prompting/chaining-state";
import { initialReasoningState, REASONING_PARTS, reasoningReducer } from "@/lib/prompting/reasoning-state";
import { useLocationHash } from "@/components/experiments/shared/use-location-hash";
import {
  contrastiveReducer,
  decompositionReducer,
  delimiterReducer,
  initialContrastiveState,
  initialDecompositionState,
  initialDelimiterState,
  initialPersonaState,
  initialShotState,
  initialVerifyState,
  personaReducer,
  shotReducer,
  verifyReducer,
} from "@/lib/prompting/techniques-state";
import { PT_EXPLORERS, partForHash, ptExplorerForHash } from "./explorers";
import { ContrastiveExplorer, DecompositionExplorer, DelimiterExplorer, RoleExplorer, ShotExplorer, VerifyExplorer } from "./TechniquesExplorers";

function LoadingExplorer() {
  return <p className="rounded-2xl bg-surface p-6 text-sm text-muted">Loading the explorer…</p>;
}

// Explorers G and H are the largest; they load as separate chunks only when their tab is opened.
// Their reducers stay here, so edits survive switching tabs.
const ReasoningExplorer = dynamic(() => import("./ReasoningExplorer").then((m) => m.ReasoningExplorer), { loading: LoadingExplorer });
const ChainingExplorer = dynamic(() => import("./ChainingExplorer").then((m) => m.ChainingExplorer), { loading: LoadingExplorer });

/**
 * The Prompting Techniques lab: explorer tabs in the URL hash, and one reducer per explorer. State is
 * kept for the whole visit, so switching tabs never loses edits.
 */
export function TechniquesLab() {
  const hash = useLocationHash();
  const current = ptExplorerForHash(hash);
  const [shot, shotDispatch] = useReducer(shotReducer, undefined, initialShotState);
  const [persona, personaDispatch] = useReducer(personaReducer, undefined, initialPersonaState);
  const [contrastive, contrastiveDispatch] = useReducer(contrastiveReducer, undefined, initialContrastiveState);
  const [delimiter, delimiterDispatch] = useReducer(delimiterReducer, undefined, initialDelimiterState);
  const [decomposition, decompositionDispatch] = useReducer(decompositionReducer, undefined, () => initialDecompositionState());
  const [verify, verifyDispatch] = useReducer(verifyReducer, undefined, () => initialVerifyState());
  const [reasoning, reasoningDispatch] = useReducer(reasoningReducer, undefined, initialReasoningState);
  const [chaining, chainingDispatch] = useReducer(chainingReducer, undefined, initialChainingState);
  return (
    <div className="flex flex-col gap-6">
      <nav aria-label="Prompting technique explorers">
        <ul className="flex flex-wrap gap-2 rounded-2xl bg-surface p-2">
          {PT_EXPLORERS.map((e, i) => {
            const active = e.id === current.id;
            return (
              <li key={e.id}>
                <a href={`#${e.id}`} aria-current={active ? "page" : undefined} className={`block rounded-xl px-4 py-2 text-sm font-medium focus-visible:outline-2 focus-visible:outline-accent ${active ? "bg-accent text-white" : "text-muted hover:bg-canvas hover:text-fg"}`}>
                  <span className="mr-1.5 font-mono text-xs opacity-70">{String.fromCharCode(65 + i)}</span>
                  {e.label}
                </a>
              </li>
            );
          })}
        </ul>
      </nav>
      <section aria-labelledby="pt-explorer-heading" className="flex flex-col gap-4">
        <div className="flex flex-col gap-1">
          <h3 id="pt-explorer-heading" className="text-lg font-semibold text-fg">
            {current.label}
          </h3>
          <p className="text-sm text-muted">{current.summary}</p>
        </div>
        {current.id === "shots" && <ShotExplorer state={shot} dispatch={shotDispatch} />}
        {current.id === "roles" && <RoleExplorer state={persona} dispatch={personaDispatch} />}
        {current.id === "contrastive" && <ContrastiveExplorer state={contrastive} dispatch={contrastiveDispatch} />}
        {current.id === "delimiters" && <DelimiterExplorer state={delimiter} dispatch={delimiterDispatch} />}
        {current.id === "decomposition" && <DecompositionExplorer state={decomposition} dispatch={decompositionDispatch} />}
        {current.id === "verify" && <VerifyExplorer state={verify} dispatch={verifyDispatch} />}
        {current.id === "reasoning" && <ReasoningExplorer state={reasoning} dispatch={reasoningDispatch} part={partForHash(hash, REASONING_PARTS)} />}
        {current.id === "chaining" && <ChainingExplorer state={chaining} dispatch={chainingDispatch} part={partForHash(hash, CHAINING_PARTS)} />}
      </section>
    </div>
  );
}
