"use client";

import { useReducer } from "react";
import { useLocationHash } from "@/components/experiments/shared/use-location-hash";
import { MathText } from "@/components/multi-head/ui";
import { ActivationsExplorer, FfnExplorer, NormsExplorer, PrePostExplorer, ResidualExplorer, StackExplorer } from "./BlockExplorers";
import { TB_EXPLORERS, tbExplorerForHash } from "./explorers";
import {
  activationReducer,
  compareReducer,
  ffnReducer,
  INITIAL_ACTIVATION,
  INITIAL_COMPARE,
  INITIAL_FFN,
  INITIAL_NORM,
  INITIAL_RESIDUAL,
  INITIAL_STACK,
  normReducer,
  residualReducer,
  stackReducer,
} from "./state";

/** The Transformer Blocks lab: explorer tabs (URL hash) and the state each keeps while you switch. */
export function TransformerBlocksLab() {
  const current = tbExplorerForHash(useLocationHash());
  const [activation, activationDispatch] = useReducer(activationReducer, INITIAL_ACTIVATION);
  const [ffn, ffnDispatch] = useReducer(ffnReducer, INITIAL_FFN);
  const [residual, residualDispatch] = useReducer(residualReducer, INITIAL_RESIDUAL);
  const [norm, normDispatch] = useReducer(normReducer, INITIAL_NORM);
  const [compare, compareDispatch] = useReducer(compareReducer, INITIAL_COMPARE);
  const [stack, stackDispatch] = useReducer(stackReducer, INITIAL_STACK);

  return (
    <div className="flex flex-col gap-6">
      <nav aria-label="Transformer block explorers">
        <ul className="flex flex-wrap gap-2 rounded-2xl bg-surface p-2">
          {TB_EXPLORERS.map((explorer, index) => {
            const active = explorer.id === current.id;
            return (
              <li key={explorer.id}>
                <a href={`#${explorer.id}`} aria-current={active ? "page" : undefined} className={`block rounded-xl px-4 py-2 text-sm font-medium focus-visible:outline-2 focus-visible:outline-accent ${active ? "bg-accent text-white" : "text-muted hover:bg-canvas hover:text-fg"}`}>
                  <span className="mr-1.5 font-mono text-xs opacity-70">{index + 1}</span>
                  {explorer.label}
                </a>
              </li>
            );
          })}
        </ul>
      </nav>
      <section aria-labelledby="tb-explorer-heading" className="flex flex-col gap-4">
        <div className="flex flex-col gap-1">
          <h3 id="tb-explorer-heading" className="text-lg font-semibold text-fg">
            {current.label}
          </h3>
          <p className="text-sm text-muted">
            <MathText text={current.summary} />
          </p>
        </div>
        {current.id === "activations" && <ActivationsExplorer state={activation} dispatch={activationDispatch} />}
        {current.id === "ffn" && <FfnExplorer state={ffn} dispatch={ffnDispatch} />}
        {current.id === "residual" && <ResidualExplorer state={residual} dispatch={residualDispatch} />}
        {current.id === "norms" && <NormsExplorer state={norm} dispatch={normDispatch} />}
        {current.id === "pre-post" && <PrePostExplorer state={compare} dispatch={compareDispatch} />}
        {current.id === "block" && <StackExplorer state={stack} dispatch={stackDispatch} />}
      </section>
    </div>
  );
}
