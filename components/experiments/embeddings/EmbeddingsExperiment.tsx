import { Callout } from "@/components/learn/lesson/Callout";
import { EmbeddingsLab } from "./EmbeddingsLab";

/**
 * The Embeddings Experiment page body. A Server Component: it renders the static
 * introduction and mounts the interactive lab.
 */
export function EmbeddingsExperiment() {
  return (
    <div className="flex flex-col gap-6">
      <header className="flex flex-col gap-2">
        <h2 className="text-xl font-semibold tracking-tight text-fg sm:text-2xl">Embeddings Lab</h2>
        <p className="max-w-3xl text-base leading-7 text-muted">
          Follow token IDs into the embedding matrix: select tokens, watch rows light up, edit the numbers and see
          what the size of the table costs, then compare vectors by dot product and cosine similarity.
        </p>
        <p className="max-w-3xl text-sm leading-6 text-muted">
          Explorers for a training step and for positional embeddings are not built yet; they will be added in a later update.
        </p>
      </header>

      <Callout
        tone="note"
        title="Real calculations, educational values"
        text="Every result is calculated in your browser, but the vocabulary and the matrix are small hand-made examples, the same ones as in the Learn lesson. No trained model produced these numbers."
      />

      <EmbeddingsLab />
    </div>
  );
}
