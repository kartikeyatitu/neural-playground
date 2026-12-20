import type { ReactNode } from "react";
import type { LayerStage } from "@/content/implement/multi-head-attention/course-lessons";
import { HEAD_STYLES } from "@/components/multi-head/palette";
import { MathText } from "@/components/multi-head/ui";

/** Each stage of the layer: what it does and the function that does it. */
const STAGES: Record<Exclude<LayerStage, "cost">, { label: string; fn: string; shape: string }> = {
  config: { label: "Validate", fn: "validateMultiHeadConfig", shape: "d_k, d_v" },
  positions: { label: "Add positions once", fn: "addPositions", shape: "[n × d_model]" },
  project: { label: "Packed Q, K, V", fn: "createQueryKeyValue", shape: "[n × h·d_k]" },
  split: { label: "Split into heads", fn: "splitHeads", shape: "h × [n × d_k]" },
  rope: { label: "RoPE on Q_i, K_i", fn: "applyRotaryPositions", shape: "[n × d_k]" },
  mask: { label: "Shared mask", fn: "resolveAttentionMask", shape: "[n × n]" },
  attention: { label: "Attention", fn: "scaledDotProductAttention", shape: "[n × d_v]" },
  concat: { label: "Concatenate", fn: "concatenateHeads", shape: "[n × h·d_v]" },
  output: { label: "Output projection W^O", fn: "linearProjection", shape: "[n × d_model]" },
};

function Stage({ id, lit }: { id: Exclude<LayerStage, "cost">; lit: boolean }) {
  const stage = STAGES[id];
  return (
    <li className={`flex min-w-36 flex-col gap-0.5 rounded-lg border px-2.5 py-1.5 ${lit ? "border-accent bg-accent/15" : "border-line bg-canvas/60"}`} aria-current={lit ? "step" : undefined}>
      <span className={`text-xs font-medium ${lit ? "text-fg" : "text-muted"}`}>
        <MathText text={stage.label} />
        {lit && <span className="sr-only"> (this lesson)</span>}
      </span>
      <code className="font-mono text-[11px] text-blue-300">{stage.fn}</code>
      <span className="font-mono text-[10px] text-muted">
        <MathText text={stage.shape} />
      </span>
    </li>
  );
}

const Arrow = ({ down = false }: { down?: boolean }) => (
  <li aria-hidden="true" className={`text-muted ${down ? "pl-6 leading-none" : "self-center"}`}>
    {down ? "↓" : "→"}
  </li>
);

/**
 * The layer as the code builds it: shared stages, then one lane per head (two drawn, standing for h),
 * then the stages that join them. The lesson's own stages are highlighted. Plain HTML, so it wraps on
 * narrow screens and every label is real text.
 */
export function LayerDiagram({ caption, highlight }: { caption: string; highlight: readonly LayerStage[] }) {
  const lit = (stage: LayerStage) => highlight.includes(stage);
  const lane = (head: number): ReactNode => (
    <div key={head} className="flex flex-col gap-1.5 rounded-xl border border-dashed p-2" style={{ borderColor: HEAD_STYLES[head]?.hex }}>
      <span className="text-[11px] font-medium" style={{ color: HEAD_STYLES[head]?.hex }}>
        {head === 0 ? "Head 1" : "… Head h: one lane per head, all with the same mask"}
      </span>
      <ol className="flex flex-col items-start gap-1">
        <Stage id="rope" lit={lit("rope")} />
        <Arrow down />
        <Stage id="mask" lit={lit("mask")} />
        <Arrow down />
        <Stage id="attention" lit={lit("attention")} />
      </ol>
    </div>
  );
  return (
    <figure className="flex min-w-0 flex-col gap-3 rounded-2xl border border-line bg-canvas/40 p-4">
      <figcaption className="text-sm font-medium text-fg">
        <MathText text={caption} />
      </figcaption>
      <ol className="flex flex-wrap items-stretch gap-1.5" aria-label="Before the heads">
        <Stage id="config" lit={lit("config")} />
        <Arrow />
        <Stage id="positions" lit={lit("positions")} />
        <Arrow />
        <Stage id="project" lit={lit("project")} />
        <Arrow />
        <Stage id="split" lit={lit("split")} />
      </ol>
      <div className="grid gap-2 md:grid-cols-2" aria-label="Inside every head">
        {[0, 1].map(lane)}
      </div>
      <ol className="flex flex-wrap items-stretch gap-1.5" aria-label="After the heads">
        <Stage id="concat" lit={lit("concat")} />
        <Arrow />
        <Stage id="output" lit={lit("output")} />
      </ol>
      {lit("cost") && (
        <p className="rounded-lg border border-accent bg-accent/15 px-3 py-2 text-xs text-fg">
          This lesson counts every stage: <code className="font-mono text-blue-300">multiHeadParameterCount</code>, <code className="font-mono text-blue-300">multiHeadAttentionCost</code> and{" "}
          <code className="font-mono text-blue-300">multiHeadMemoryEstimate</code>, without building any matrix.
        </p>
      )}
    </figure>
  );
}
