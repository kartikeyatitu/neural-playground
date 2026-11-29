import type { FlowStep } from "@/content/lessons/types";

interface FlowDiagramProps {
  caption: string;
  steps: readonly FlowStep[];
  note?: string;
}

/**
 * A compact left-to-right chain such as "Raw text → Tokenizer → Token IDs → …".
 * Data stages are boxed (with an optional example); processing steps are plain labels.
 * It wraps onto several lines on narrow screens and reads as an ordered list.
 */
export function FlowDiagram({ caption, steps, note }: FlowDiagramProps) {
  return (
    <figure className="flex flex-col gap-4 rounded-2xl bg-surface p-5 sm:p-6">
      <figcaption className="font-medium text-fg">{caption}</figcaption>
      <ol className="flex flex-wrap items-center gap-x-2 gap-y-3">
        {steps.map((step, index) => (
          <li key={`${index}-${step.label}`} className="flex items-center gap-2">
            {index > 0 && (
              <span aria-hidden="true" className="text-muted">
                →
              </span>
            )}
            {step.kind === "data" ? (
              <span className="flex flex-col rounded-lg border border-line bg-canvas px-3 py-1.5">
                <span className="text-sm font-medium text-fg">{step.label}</span>
                {step.detail && <span className="font-mono text-xs text-blue-300">{step.detail}</span>}
              </span>
            ) : (
              <span className="text-sm text-muted">{step.label}</span>
            )}
          </li>
        ))}
      </ol>
      {note && <p className="border-t border-line pt-3 text-xs text-muted">{note}</p>}
    </figure>
  );
}
