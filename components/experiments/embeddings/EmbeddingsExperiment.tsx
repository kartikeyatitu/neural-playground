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
          Follow token IDs into the embedding matrix and see what its size costs, then explore the geometry embeddings live in:
          similarity in 2D, vectors in 3D and 4D, and a four-dimensional cube.
        </p>
        <p className="max-w-3xl text-sm leading-6 text-muted">
          Training steps and positional vectors are worked through in code in the Implement lessons.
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
