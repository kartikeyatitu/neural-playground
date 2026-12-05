import { Callout } from "@/components/learn/lesson/Callout";
import { TokenizationLab } from "./TokenizationLab";

/**
 * The Tokenization Experiment page body: the Tokenization Visual Lab.
 * A Server Component: it renders the static introduction and mounts the interactive lab.
 */
export function TokenizationExperiment() {
  return (
    <div className="flex flex-col gap-6">
      <header className="flex flex-col gap-2">
        <h2 className="text-xl font-semibold tracking-tight text-fg sm:text-2xl">Tokenization Visual Lab</h2>
        <p className="max-w-3xl text-base leading-7 text-muted">
          Type any text and watch it move through a tokenizer: normalization, splitting, the algorithm itself and the
          final token IDs. Switch algorithms to see why the same text gives different tokens.
        </p>
      </header>

      <Callout
        tone="note"
        title="Real computation, educational tokenizers"
        text="Everything here is computed in your browser from your text, by small tokenizers built for teaching. BPE learns its merges from a short training text on this page; WordPiece, word-level and character-level use small hand-written vocabularies; Unigram uses hand-assigned scores. Token IDs and counts will not match GPT, BERT, Llama or any other production tokenizer."
      />

      <TokenizationLab />
    </div>
  );
}
