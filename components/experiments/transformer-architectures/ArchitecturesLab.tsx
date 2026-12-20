"use client";

import { useReducer } from "react";
import { useLocationHash } from "@/components/experiments/shared/use-location-hash";
import { MathText } from "@/components/multi-head/ui";
import { CrossExplorer, DecoderExplorer, EncDecExplorer, EncoderExplorer, FamiliesExplorer, MasksExplorer } from "./ArchExplorers";
import { TA_EXPLORERS, taExplorerForHash } from "./explorers";
import { INITIAL_CROSS, INITIAL_FAMILY, INITIAL_FORWARD, INITIAL_MASK, crossReducer, familyReducer, forwardReducer, maskReducer } from "./state";

/** The Transformer Architectures lab: explorer tabs (URL hash) and the state each keeps. */
export function ArchitecturesLab() {
  const current = taExplorerForHash(useLocationHash());
  const [family, familyDispatch] = useReducer(familyReducer, INITIAL_FAMILY);
  const [mask, maskDispatch] = useReducer(maskReducer, INITIAL_MASK);
  const [cross, crossDispatch] = useReducer(crossReducer, INITIAL_CROSS);
  const [encoder, encoderDispatch] = useReducer(forwardReducer, INITIAL_FORWARD);
  const [decoder, decoderDispatch] = useReducer(forwardReducer, INITIAL_FORWARD);
  const [encDec, encDecDispatch] = useReducer(forwardReducer, INITIAL_FORWARD);
  return (
    <div className="flex flex-col gap-6">
      <nav aria-label="Transformer architecture explorers">
        <ul className="flex flex-wrap gap-2 rounded-2xl bg-surface p-2">
          {TA_EXPLORERS.map((e, i) => {
            const active = e.id === current.id;
            return (
              <li key={e.id}>
                <a href={`#${e.id}`} aria-current={active ? "page" : undefined} className={`block rounded-xl px-4 py-2 text-sm font-medium focus-visible:outline-2 focus-visible:outline-accent ${active ? "bg-accent text-white" : "text-muted hover:bg-canvas hover:text-fg"}`}>
                  <span className="mr-1.5 font-mono text-xs opacity-70">{i + 1}</span>
                  {e.label}
                </a>
              </li>
            );
          })}
        </ul>
      </nav>
      <section aria-labelledby="ta-explorer-heading" className="flex flex-col gap-4">
        <div className="flex flex-col gap-1">
          <h3 id="ta-explorer-heading" className="text-lg font-semibold text-fg">
            {current.label}
          </h3>
          <p className="text-sm text-muted">
            <MathText text={current.summary} />
          </p>
        </div>
        {current.id === "families" && <FamiliesExplorer state={family} dispatch={familyDispatch} />}
        {current.id === "masks" && <MasksExplorer state={mask} dispatch={maskDispatch} />}
        {current.id === "cross" && <CrossExplorer state={cross} dispatch={crossDispatch} />}
        {current.id === "encoder" && <EncoderExplorer state={encoder} dispatch={encoderDispatch} />}
        {current.id === "decoder" && <DecoderExplorer state={decoder} dispatch={decoderDispatch} />}
        {current.id === "enc-dec" && <EncDecExplorer state={encDec} dispatch={encDecDispatch} />}
      </section>
    </div>
  );
}
