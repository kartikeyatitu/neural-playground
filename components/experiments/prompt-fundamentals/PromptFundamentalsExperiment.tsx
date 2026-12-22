import { Callout } from "@/components/learn/lesson/Callout";
import { PromptBuilderLab } from "./PromptBuilderLab";

/**
 * The Prompt Fundamentals Experiment. A Server Component: the heading and explanation are static
 * HTML; only the builder below is a Client Component.
 */
export function PromptFundamentalsExperiment() {
  return (
    <div className="flex flex-col gap-6">
      <header className="flex flex-col gap-2">
        <h2 className="text-xl font-semibold tracking-tight text-fg sm:text-2xl">Prompt Builder and ablation lab</h2>
        <p className="max-w-3xl text-base leading-7 text-muted">
          Assemble a prompt from its six components, then remove components one at a time and compare the complete prompt with the modified one.
        </p>
      </header>
      <Callout
        tone="note"
        title="Prompt construction only: no model is called"
        text="Building the prompt is deterministic: the same components always produce the same text, computed in your browser by `buildPrompt`. What a model would reply is a separate, probabilistic step that this lab never performs or imitates, so no responses, token counts, costs or latencies are shown. Copy a prompt to try it with a model yourself, holding the model and settings fixed as the Learn lesson describes."
      />
      <PromptBuilderLab />
    </div>
  );
}
