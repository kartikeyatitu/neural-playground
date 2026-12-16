"use client";

import dynamic from "next/dynamic";
import { useReducer } from "react";
import { useLocationHash } from "@/components/experiments/shared/use-location-hash";
import { CompareExplorer } from "./CompareExplorer";
import { EXPLORERS } from "./explorers";
import {
  INITIAL_COMPARE_STATE,
  INITIAL_FREQUENCY_STATE,
  INITIAL_LEARNED_STATE,
  INITIAL_ORDER_STATE,
  INITIAL_SINUSOIDAL_STATE,
  compareReducer,
  frequencyReducer,
  learnedReducer,
  orderReducer,
  sinusoidalReducer,
} from "./lab-state";
import { LearnedExplorer } from "./LearnedExplorer";
import { OrderExplorer } from "./OrderExplorer";
import { INITIAL_ROPE_STATE, ropeReducer } from "./rope-state";

/** The heavier explorers (large SVG grids and charts) load only when opened. */
function LoadingExplorer() {
  return <p className="rounded-2xl bg-surface p-6 text-sm text-muted">Loading the explorer…</p>;
}
const SinusoidalExplorer = dynamic(() => import("./SinusoidalExplorer").then((m) => m.SinusoidalExplorer), { loading: LoadingExplorer });
const FrequencyExplorer = dynamic(() => import("./FrequencyExplorer").then((m) => m.FrequencyExplorer), { loading: LoadingExplorer });
const RopeExplorer = dynamic(() => import("./RopeExplorer").then((m) => m.RopeExplorer), { loading: LoadingExplorer });

/**
 * The Positional Encoding lab: explorer tabs plus the state they share. All state lives here, so
 * switching explorers keeps each one as the learner left it; the maths lives in lib/positional.
 */
export function PositionalLab() {
  const hash = useLocationHash();
  const current = EXPLORERS.find((explorer) => explorer.id === hash) ?? EXPLORERS[0];

  const [order, orderDispatch] = useReducer(orderReducer, INITIAL_ORDER_STATE);
  const [sinusoidal, sinusoidalDispatch] = useReducer(sinusoidalReducer, INITIAL_SINUSOIDAL_STATE);
  const [frequency, frequencyDispatch] = useReducer(frequencyReducer, INITIAL_FREQUENCY_STATE);
  const [learned, learnedDispatch] = useReducer(learnedReducer, INITIAL_LEARNED_STATE);
  const [rope, ropeDispatch] = useReducer(ropeReducer, INITIAL_ROPE_STATE);
  const [compare, compareDispatch] = useReducer(compareReducer, INITIAL_COMPARE_STATE);

  return (
    <div className="flex flex-col gap-6">
      <nav aria-label="Positional encoding explorers">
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
        {current.id === "order" && <OrderExplorer state={order} dispatch={orderDispatch} />}
        {current.id === "sinusoidal" && <SinusoidalExplorer state={sinusoidal} dispatch={sinusoidalDispatch} />}
        {current.id === "frequencies" && <FrequencyExplorer state={frequency} dispatch={frequencyDispatch} />}
        {current.id === "learned" && <LearnedExplorer state={learned} dispatch={learnedDispatch} />}
        {current.id === "rope" && <RopeExplorer state={rope} dispatch={ropeDispatch} />}
        {current.id === "compare" && <CompareExplorer state={compare} dispatch={compareDispatch} />}
      </section>
    </div>
  );
}
