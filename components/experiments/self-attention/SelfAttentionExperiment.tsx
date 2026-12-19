import { Callout } from "@/components/learn/lesson/Callout";
import { SelfAttentionLab } from "./SelfAttentionLab";

/**
 * The Self-Attention Experiment page body. A Server Component: it renders the static
 * introduction and mounts the interactive lab.
 */
export function SelfAttentionExperiment() {
  return (
    <div className="flex flex-col gap-6">
      <header className="flex flex-col gap-2">
        <h2 className="text-xl font-semibold tracking-tight text-fg sm:text-2xl">Self-Attention Lab</h2>
        <p className="max-w-3xl text-base leading-7 text-muted">
          Build queries, keys and values, compare every query with every key, turn scores into weights, mix the values, and see what causal and
          padding masks and positional information change.
        </p>
      </header>

      <Callout
        tone="note"
        title="Real calculations, illustrative values"
        text="Every number is calculated in your browser by lib/attention, the same tested functions the lesson uses. The inputs, weights and learned position table are small hand-made examples, not parameters of any trained model."
      />

      <SelfAttentionLab />
    </div>
  );
}
