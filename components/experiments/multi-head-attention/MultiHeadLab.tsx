"use client";

import { useReducer } from "react";
import { useLocationHash } from "@/components/experiments/shared/use-location-hash";
import { CompareExplorer } from "./CompareExplorer";
import { compareReducer, INITIAL_COMPARE_STATE } from "./compare-state";
import { configReducer, INITIAL_CONFIG_STATE } from "./config-state";
import { explorerForHash, MULTI_HEAD_EXPLORERS } from "./explorers";
import { HeadExplorer } from "./HeadExplorer";
import { headReducer, INITIAL_HEAD_STATE } from "./head-state";
import { MathText } from "@/components/multi-head/ui";
import { OutputExplorer } from "./OutputExplorer";
import { INITIAL_OUTPUT_STATE, outputReducer } from "./output-state";
import { PipelineExplorer } from "./PipelineExplorer";
import { INITIAL_PIPELINE_STATE, pipelineReducer } from "./pipeline-state";
import { ProjectionsExplorer } from "./ProjectionsExplorer";
import { INITIAL_PROJECTION_STATE, projectionReducer } from "./projection-state";
import { ShapesExplorer } from "./ShapesExplorer";

/**
 * The Multi-Head Attention lab: explorer tabs (one per URL hash) and the state they keep. All state
 * lives here, so switching explorers keeps each one as the learner left it. Calculations happen in
 * the pure *-state.ts modules, which call lib/attention.
 */
export function MultiHeadLab() {
  const current = explorerForHash(useLocationHash());

  const [config, configDispatch] = useReducer(configReducer, INITIAL_CONFIG_STATE);
  const [projection, projectionDispatch] = useReducer(projectionReducer, INITIAL_PROJECTION_STATE);
  const [head, headDispatch] = useReducer(headReducer, INITIAL_HEAD_STATE);
  const [compare, compareDispatch] = useReducer(compareReducer, INITIAL_COMPARE_STATE);
  const [output, outputDispatch] = useReducer(outputReducer, INITIAL_OUTPUT_STATE);
  const [pipeline, pipelineDispatch] = useReducer(pipelineReducer, INITIAL_PIPELINE_STATE);

  return (
    <div className="flex flex-col gap-6">
      <nav aria-label="Multi-head attention explorers">
        <ul className="flex flex-wrap gap-2 rounded-2xl bg-surface p-2">
          {MULTI_HEAD_EXPLORERS.map((explorer, index) => {
            const active = explorer.id === current.id;
            return (
              <li key={explorer.id}>
                <a
                  href={`#${explorer.id}`}
                  aria-current={active ? "page" : undefined}
                  className={`block rounded-xl px-4 py-2 text-sm font-medium focus-visible:outline-2 focus-visible:outline-accent ${active ? "bg-accent text-white" : "text-muted hover:bg-canvas hover:text-fg"}`}
                >
                  <span className="mr-1.5 font-mono text-xs opacity-70">{index + 1}</span>
                  {explorer.label}
                </a>
              </li>
            );
          })}
        </ul>
      </nav>

      <section aria-labelledby="mh-explorer-heading" className="flex flex-col gap-4">
        <div className="flex flex-col gap-1">
          <h3 id="mh-explorer-heading" className="text-lg font-semibold text-fg">
            {current.label}
          </h3>
          <p className="text-sm text-muted">
            <MathText text={current.summary} />
          </p>
        </div>
        {current.id === "shapes" && <ShapesExplorer state={config} dispatch={configDispatch} />}
        {current.id === "projections" && <ProjectionsExplorer state={projection} dispatch={projectionDispatch} />}
        {current.id === "head" && <HeadExplorer state={head} dispatch={headDispatch} />}
        {current.id === "compare" && <CompareExplorer state={compare} dispatch={compareDispatch} />}
        {current.id === "output" && <OutputExplorer state={output} dispatch={outputDispatch} />}
        {current.id === "pipeline" && <PipelineExplorer state={pipeline} dispatch={pipelineDispatch} />}
      </section>
    </div>
  );
}
