import type { PipelineStep } from "@/content/lessons/types";
import { RichText } from "./RichText";
import { SpaceLegend, TokenSequence, hasVisibleSpace } from "./TokenSequence";

interface PipelineDiagramProps {
  caption: string;
  steps: readonly PipelineStep[];
  note?: string;
}

/**
 * Step-by-step flow diagram drawn as an ordered list on a vertical rail, so it reads the
 * same on every screen size and to screen readers. Each step shows its output.
 */
export function PipelineDiagram({ caption, steps, note }: PipelineDiagramProps) {
  const showLegend = steps.some(
    (step) => step.output.kind === "pieces" && hasVisibleSpace(step.output.pieces),
  );

  return (
    <figure className="flex flex-col gap-4 rounded-2xl bg-surface p-5 sm:p-6">
      <figcaption className="font-medium text-fg">{caption}</figcaption>
      <ol className="flex flex-col">
        {steps.map((step, index) => {
          const isLast = index === steps.length - 1;
          return (
            <li key={step.title} className="grid grid-cols-[2rem_minmax(0,1fr)] gap-x-4">
              <div className="flex flex-col items-center">
                <span
                  aria-hidden="true"
                  className="flex size-8 shrink-0 items-center justify-center rounded-full border border-accent bg-canvas font-mono text-xs text-blue-300"
                >
                  {index + 1}
                </span>
                {!isLast && <span aria-hidden="true" className="w-px flex-1 bg-line" />}
              </div>
              <div className={`flex min-w-0 flex-col gap-2 ${isLast ? "" : "pb-6"}`}>
                <h3 className="pt-1 font-medium text-fg">
                  <span className="sr-only">Step {index + 1}: </span>
                  {step.title}
                </h3>
                <p className="text-sm leading-6 text-muted">
                  <RichText text={step.description} />
                </p>
                {step.output.kind === "text" ? (
                  <p className="w-fit max-w-full rounded-md border border-line bg-canvas px-3 py-1.5 font-mono text-sm break-words text-fg">
                    <span className="sr-only">Output: </span>“{step.output.value}”
                  </p>
                ) : (
                  <TokenSequence pieces={step.output.pieces} label={`Output of ${step.title}`} />
                )}
              </div>
            </li>
          );
        })}
      </ol>
      {(showLegend || note) && (
        <div className="flex flex-col gap-1 border-t border-line pt-3">
          {showLegend && <SpaceLegend />}
          {note && <p className="text-xs text-muted">{note}</p>}
        </div>
      )}
    </figure>
  );
}
