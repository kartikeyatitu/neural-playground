import { Callout } from "@/components/learn/lesson/Callout";
import { InferenceLab } from "./InferenceLab";

/** The LLM Inference Experiment page body. */
export function InferenceExperiment() {
  return (
    <div className="flex flex-col gap-6">
      <header className="flex flex-col gap-2">
        <h2 className="text-xl font-semibold tracking-tight text-fg sm:text-2xl">LLM Inference Lab</h2>
        <p className="max-w-3xl text-base leading-7 text-muted">Turn logits into probabilities, compare greedy decoding with seeded sampling, filter with top-k and top-p, penalise repetition, step through generation, watch the KV cache grow, and estimate memory and latency.</p>
      </header>
      <Callout tone="note" title="A real model with synthetic weights" text="Generation runs in your browser through lib/inference on the Module 07 decoder-only model (12-token vocabulary, d_model = 8, two layers). Its weights come from fixed seeds and are not trained, so the generated words are not meaningful; the decoding mechanics are exact. Cost and timing figures for real models are estimates." />
      <InferenceLab />
    </div>
  );
}
