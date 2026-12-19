"use client";

import { useReducer } from "react";
import { useLocationHash } from "@/components/experiments/shared/use-location-hash";
import { explorerForHash, EXPLORERS } from "./explorers";
import { HeatmapExplorer } from "./HeatmapExplorer";
import { INITIAL_HEATMAP_STATE, heatmapReducer } from "./heatmap-state";
import { MaskExplorer } from "./MaskExplorer";
import { INITIAL_MASK_STATE, maskReducer } from "./mask-state";
import { PipelineExplorer } from "./PipelineExplorer";
import { INITIAL_PIPELINE_STATE, pipelineReducer } from "./pipeline-state";
import { ProjectionExplorer } from "./ProjectionExplorer";
import { INITIAL_PROJECTION_STATE, projectionReducer } from "./projection-state";
import { ScoresExplorer } from "./ScoresExplorer";
import { INITIAL_SCORES_STATE, scoresReducer } from "./scores-state";
import { SoftmaxExplorer } from "./SoftmaxExplorer";
import { INITIAL_SOFTMAX_STATE, softmaxReducer } from "./softmax-state";

/**
 * The Self-Attention lab: explorer tabs (one per URL hash) plus the state they keep. All state
 * lives here, so switching explorers keeps each one as the learner left it. Calculations happen
 * in the pure *-state.ts modules, which call lib/attention.
 */
export function SelfAttentionLab() {
  const current = explorerForHash(useLocationHash());

  const [projection, projectionDispatch] = useReducer(projectionReducer, INITIAL_PROJECTION_STATE);
  const [scores, scoresDispatch] = useReducer(scoresReducer, INITIAL_SCORES_STATE);
  const [softmax, softmaxDispatch] = useReducer(softmaxReducer, INITIAL_SOFTMAX_STATE);
  const [heatmap, heatmapDispatch] = useReducer(heatmapReducer, INITIAL_HEATMAP_STATE);
  const [mask, maskDispatch] = useReducer(maskReducer, INITIAL_MASK_STATE);
  const [pipeline, pipelineDispatch] = useReducer(pipelineReducer, INITIAL_PIPELINE_STATE);

  return (
    <div className="flex flex-col gap-6">
      <nav aria-label="Self-attention explorers">
        <ul className="flex flex-wrap gap-2 rounded-2xl bg-surface p-2">
          {EXPLORERS.map((explorer) => {
            const active = explorer.id === current.id;
            return (
              <li key={explorer.id}>
                <a
                  href={`#${explorer.id}`}
                  aria-current={active ? "page" : undefined}
                  className={`block rounded-xl px-4 py-2 text-sm font-medium focus-visible:outline-2 focus-visible:outline-accent ${
                    active ? "bg-accent text-white" : "text-muted hover:bg-canvas hover:text-fg"
                  }`}
                >
                  {explorer.label}
                </a>
              </li>
            );
          })}
        </ul>
      </nav>

      <section aria-labelledby="explorer-heading" className="flex flex-col gap-4">
        <div className="flex flex-col gap-1">
          <h3 id="explorer-heading" className="text-lg font-semibold text-fg">
            {current.label}
          </h3>
          <p className="text-sm text-muted">{current.summary}</p>
        </div>
        {current.id === "projections" && <ProjectionExplorer state={projection} dispatch={projectionDispatch} />}
        {current.id === "scores" && <ScoresExplorer state={scores} dispatch={scoresDispatch} />}
        {current.id === "softmax" && <SoftmaxExplorer state={softmax} dispatch={softmaxDispatch} />}
        {current.id === "heatmap" && <HeatmapExplorer state={heatmap} dispatch={heatmapDispatch} />}
        {current.id === "masks" && <MaskExplorer state={mask} dispatch={maskDispatch} />}
        {current.id === "pipeline" && <PipelineExplorer state={pipeline} dispatch={pipelineDispatch} />}
      </section>
    </div>
  );
}
