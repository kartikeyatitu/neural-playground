import { Callout } from "@/components/learn/lesson/Callout";
import { TechniquesLab } from "./TechniquesLab";

/** The Prompting Techniques Experiment. A Server Component: only the lab below is a Client Component. */
export function PromptingTechniquesExperiment() {
  return (
    <div className="flex flex-col gap-6">
      <header className="flex flex-col gap-2">
        <h2 className="text-xl font-semibold tracking-tight text-fg sm:text-2xl">Prompting Techniques Lab</h2>
        <p className="max-w-3xl text-base leading-7 text-muted">
          Eight explorers: examples, personas, contrastive sets, delimiters, decomposition, verification, reasoning and prompt chaining. Each builds real prompts or runs real checks in your browser.
        </p>
      </header>
      <Callout
        tone="note"
        title="Prompt construction and deterministic checks only"
        text="No model is called. The labs build prompts with the same TypeScript functions the Implement lessons show, and run deterministic validators on hand-written sample outputs. No real model responses, token counts, costs, latencies or accuracy figures are shown, because none were measured; durations in the chaining explorer are hypothetical numbers you can edit. Counts are Unicode code points, not tokens."
      />
      <TechniquesLab />
    </div>
  );
}
