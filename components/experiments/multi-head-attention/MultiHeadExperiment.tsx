import { Callout } from "@/components/learn/lesson/Callout";
import { MultiHeadLab } from "./MultiHeadLab";

/**
 * The Multi-Head Attention Experiment page body. A Server Component: it renders the static
 * introduction and mounts the interactive lab.
 */
export function MultiHeadExperiment() {
  return (
    <div className="flex flex-col gap-6">
      <header className="flex flex-col gap-2">
        <h2 className="text-xl font-semibold tracking-tight text-fg sm:text-2xl">Multi-Head Attention Lab</h2>
        <p className="max-w-3xl text-base leading-7 text-muted">
          Size a layer and trace every tensor shape, cut packed projections into heads, follow one head from scores to output, compare heads side by side, join and
          mix them with the output projection, and run the complete layer with masks and positions.
        </p>
      </header>

      <Callout
        tone="note"
        title="Real calculations, illustrative values"
        text="Every number is calculated in your browser by lib/attention, the same tested functions the lesson and the Implement course use. Inputs and weights are hand-made or generated from fixed seeds (labelled “synthetic”): none are parameters of a trained model, so no head here has a meaning or a role."
      />

      <MultiHeadLab />
    </div>
  );
}
