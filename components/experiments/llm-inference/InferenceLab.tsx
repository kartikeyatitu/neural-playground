"use client";

import { useReducer } from "react";
import { useLocationHash } from "@/components/experiments/shared/use-location-hash";
import { MathText } from "@/components/multi-head/ui";
import { CacheExplorer, FiltersExplorer, LoopExplorer, PenaltyExplorer, PerformanceExplorer, SoftmaxExplorer, StrategiesExplorer } from "./InferenceExplorers";
import { LI_EXPLORERS, liExplorerForHash } from "./explorers";
import {
  INITIAL_CACHE,
  INITIAL_FILTER,
  INITIAL_LOOP,
  INITIAL_PENALTY,
  INITIAL_PERFORMANCE,
  INITIAL_SOFTMAX,
  INITIAL_STRATEGY,
  cacheReducer,
  filterReducer,
  loopReducer,
  penaltyReducer,
  performanceReducer,
  softmaxReducer,
  strategyReducer,
} from "./state";

/** The LLM Inference lab: explorer tabs (URL hash) and the state each keeps. */
export function InferenceLab() {
  const current = liExplorerForHash(useLocationHash());
  const [softmax, softmaxDispatch] = useReducer(softmaxReducer, INITIAL_SOFTMAX);
  const [strategy, strategyDispatch] = useReducer(strategyReducer, INITIAL_STRATEGY);
  const [filter, filterDispatch] = useReducer(filterReducer, INITIAL_FILTER);
  const [penalty, penaltyDispatch] = useReducer(penaltyReducer, INITIAL_PENALTY);
  const [loop, loopDispatch] = useReducer(loopReducer, INITIAL_LOOP);
  const [cache, cacheDispatch] = useReducer(cacheReducer, INITIAL_CACHE);
  const [performance, performanceDispatch] = useReducer(performanceReducer, INITIAL_PERFORMANCE);
  return (
    <div className="flex flex-col gap-6">
      <nav aria-label="LLM inference explorers">
        <ul className="flex flex-wrap gap-2 rounded-2xl bg-surface p-2">
          {LI_EXPLORERS.map((e, i) => {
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
      <section aria-labelledby="li-explorer-heading" className="flex flex-col gap-4">
        <div className="flex flex-col gap-1">
          <h3 id="li-explorer-heading" className="text-lg font-semibold text-fg">
            {current.label}
          </h3>
          <p className="text-sm text-muted">
            <MathText text={current.summary} />
          </p>
        </div>
        {current.id === "softmax" && <SoftmaxExplorer state={softmax} dispatch={softmaxDispatch} />}
        {current.id === "strategies" && <StrategiesExplorer state={strategy} dispatch={strategyDispatch} />}
        {current.id === "filters" && <FiltersExplorer state={filter} dispatch={filterDispatch} />}
        {current.id === "penalty" && <PenaltyExplorer state={penalty} dispatch={penaltyDispatch} />}
        {current.id === "loop" && <LoopExplorer state={loop} dispatch={loopDispatch} />}
        {current.id === "cache" && <CacheExplorer state={cache} dispatch={cacheDispatch} />}
        {current.id === "performance" && <PerformanceExplorer state={performance} dispatch={performanceDispatch} />}
      </section>
    </div>
  );
}
