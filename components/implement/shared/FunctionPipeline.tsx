import { MathText } from "@/components/multi-head/ui";
import type { PipelineStage } from "@/content/implement/types";

/**
 * A module's implementation as a chain of functions, with the current lesson's stages highlighted.
 * Plain HTML: it wraps on narrow screens and every label is real text.
 */
export function FunctionPipeline({ caption, stages, highlight }: { caption: string; stages: readonly PipelineStage[]; highlight: readonly string[] }) {
  return (
    <figure className="flex min-w-0 flex-col gap-3 rounded-2xl border border-line bg-canvas/40 p-4">
      <figcaption className="text-sm font-medium text-fg">
        <MathText text={caption} />
      </figcaption>
      <ol className="flex flex-wrap items-stretch gap-1.5" aria-label="Implementation pipeline">
        {stages.map((stage, i) => {
          const lit = highlight.includes(stage.id);
          return (
            <li key={stage.id} className="flex items-center gap-1.5">
              {i > 0 && (
                <span aria-hidden="true" className="text-muted">
                  →
                </span>
              )}
              <span className={`flex min-w-32 flex-col gap-0.5 rounded-lg border px-2.5 py-1.5 ${lit ? "border-accent bg-accent/15" : "border-line bg-canvas/60"}`} aria-current={lit ? "step" : undefined}>
                <span className={`text-xs font-medium ${lit ? "text-fg" : "text-muted"}`}>
                  <MathText text={stage.label} />
                  {lit && <span className="sr-only"> (this lesson)</span>}
                </span>
                <code className="font-mono text-[11px] text-blue-300">{stage.fn}</code>
                <span className="font-mono text-[10px] text-muted">
                  <MathText text={stage.shape} />
                </span>
              </span>
            </li>
          );
        })}
      </ol>
    </figure>
  );
}
