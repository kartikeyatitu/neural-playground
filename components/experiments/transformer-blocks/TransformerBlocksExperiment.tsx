import { Callout } from "@/components/learn/lesson/Callout";
import { TransformerBlocksLab } from "./TransformerBlocksLab";

/** The Transformer Blocks Experiment page body (a Server Component around the interactive lab). */
export function TransformerBlocksExperiment() {
  return (
    <div className="flex flex-col gap-6">
      <header className="flex flex-col gap-2">
        <h2 className="text-xl font-semibold tracking-tight text-fg sm:text-2xl">Transformer Blocks Lab</h2>
        <p className="max-w-3xl text-base leading-7 text-muted">
          Compare activation functions, take a feed-forward network and SwiGLU apart, add residuals, normalise token rows, put Pre-LN and Post-LN side by side, and run a stack of complete blocks.
        </p>
      </header>
      <Callout
        tone="note"
        title="Real calculations, illustrative values"
        text="Every number is computed in your browser by lib/transformer and lib/attention, the same tested functions the lesson and course use. Weights are hand-made or generated from fixed seeds, never trained. Dropout is off: you see the inference path."
      />
      <TransformerBlocksLab />
    </div>
  );
}
