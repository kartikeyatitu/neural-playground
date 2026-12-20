import { Callout } from "@/components/learn/lesson/Callout";
import { ArchitecturesLab } from "./ArchitecturesLab";

/** The Transformer Architectures Experiment page body. */
export function ArchitecturesExperiment() {
  return (
    <div className="flex flex-col gap-6">
      <header className="flex flex-col gap-2">
        <h2 className="text-xl font-semibold tracking-tight text-fg sm:text-2xl">Transformer Architectures Lab</h2>
        <p className="max-w-3xl text-base leading-7 text-muted">Compare the three families, switch masks, wire a decoder to an encoder with cross-attention, and run complete encoder-only, decoder-only and encoder–decoder forward passes.</p>
      </header>
      <Callout tone="note" title="A real model with synthetic weights" text="Every forward pass runs in your browser through lib/architectures (built on the attention and block libraries) on a 12-token vocabulary with d_model = 8. The weights are generated from fixed seeds, not trained: the mechanics are real, the predicted words are not meaningful." />
      <ArchitecturesLab />
    </div>
  );
}
