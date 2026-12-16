import { Callout } from "@/components/learn/lesson/Callout";
import { PositionalLab } from "./PositionalLab";

/**
 * The Positional Encoding Experiment page body. A Server Component: it renders the static
 * introduction and mounts the interactive lab.
 */
export function PositionalExperiment() {
  return (
    <div className="flex flex-col gap-6">
      <header className="flex flex-col gap-2">
        <h2 className="text-xl font-semibold tracking-tight text-fg sm:text-2xl">Positional Encoding Lab</h2>
        <p className="max-w-3xl text-base leading-7 text-muted">
          See why attention needs position information, build sinusoidal encodings and inspect their frequencies, look up a learned position table,
          and rotate queries and keys with RoPE.
        </p>
      </header>

      <Callout
        tone="note"
        title="Real calculations, educational values"
        text="Every result is calculated in your browser with the same functions the lesson uses. Sinusoidal values are exact outputs of the published formula. Token vectors, queries, keys and the learned table are small hand-made examples, not parameters of any trained model, and the attention step is simplified (no learned weight matrices)."
      />

      <PositionalLab />
    </div>
  );
}
