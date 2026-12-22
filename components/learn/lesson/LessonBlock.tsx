import Link from "next/link";
import { ContributionsFigure, MaskFigure, MatMulFigure, ProjectionFigure, SoftmaxFigure, TensorFigure } from "@/components/attention/AttentionFigures";
import { AttentionMap } from "@/components/attention/AttentionMap";
import { TokenFocus } from "@/components/attention/TokenFocus";
import { LlmFigureView } from "@/components/llm/LlmFigureView";
import { MultiHeadFigureView } from "@/components/multi-head/MultiHeadFigureView";
import { TokenizationFigureView } from "@/components/tokenization/TokenizationFigureView";
import { PromptingFigure } from "@/components/prompting/PromptingFigure";
import { KnowledgeCheck } from "@/components/implement/shared/KnowledgeCheck";
import { isHrefAvailable } from "@/content/module-registry";
import type { LessonBlock as LessonBlockData } from "@/content/lessons/types";
import { Callout } from "./Callout";
import { DataTable } from "./DataTable";
import { FlowDiagram } from "./FlowDiagram";
import { FormulaBlock } from "./FormulaBlock";
import { HeatmapDiagram } from "./HeatmapDiagram";
import { MatrixDiagram } from "./MatrixDiagram";
import { PipelineDiagram } from "./PipelineDiagram";
import { RichText } from "./RichText";
import { SeriesChart } from "./SeriesChart";
import { SpaceLegend, TokenSequence, hasVisibleSpace } from "./TokenSequence";
import { VectorPlot } from "./VectorPlot";

interface LessonBlockProps {
  block: LessonBlockData;
  /** Stable, page-unique ID for blocks that need one (e.g. table captions). */
  id: string;
}

/**
 * Maps one typed content block to its component. The switch is exhaustive:
 * adding a block type to content/lessons/types.ts without handling it here is a type error.
 */
export function LessonBlock({ block, id }: LessonBlockProps) {
  switch (block.type) {
    case "paragraph":
      return (
        <p className="text-base leading-7 text-muted">
          <RichText text={block.text} />
        </p>
      );

    case "list": {
      const ListTag = block.ordered ? "ol" : "ul";
      return (
        <ListTag
          className={`flex flex-col gap-2 pl-5 text-base leading-7 text-muted ${
            block.ordered ? "list-decimal marker:font-mono marker:text-blue-300" : "list-disc marker:text-line"
          }`}
        >
          {block.items.map((item) => (
            <li key={item} className="pl-1">
              <RichText text={item} />
            </li>
          ))}
        </ListTag>
      );
    }

    case "callout":
      return <Callout tone={block.tone} title={block.title} text={block.text} />;

    case "definitions":
      return (
        <dl className="grid grid-cols-1 gap-3 sm:grid-cols-3">
          {block.items.map((item) => (
            <div key={item.term} className="flex flex-col gap-1.5 rounded-2xl bg-surface p-4">
              <dt className="font-medium text-fg">{item.term}</dt>
              <dd className="text-sm leading-6 text-muted">
                <RichText text={item.definition} />
              </dd>
            </div>
          ))}
        </dl>
      );

    case "tokens":
      return (
        <figure className="flex flex-col gap-4 rounded-2xl bg-surface p-5 sm:p-6">
          <figcaption className="flex flex-col gap-1">
            <span className="font-medium text-fg">{block.caption}</span>
            <span className="font-mono text-sm text-muted">“{block.source}”</span>
          </figcaption>
          <TokenSequence pieces={block.pieces} label={`Tokens for: ${block.source}`} />
          {(hasVisibleSpace(block.pieces) || block.note) && (
            <div className="flex flex-col gap-1 border-t border-line pt-3">
              {hasVisibleSpace(block.pieces) && <SpaceLegend />}
              {block.note && <p className="text-xs text-muted">{block.note}</p>}
            </div>
          )}
        </figure>
      );

    case "table":
      return <DataTable id={id} caption={block.caption} columns={block.columns} rows={block.rows} />;

    case "flow":
      return (
        <FlowDiagram caption={block.caption} steps={block.steps} {...(block.note ? { note: block.note } : {})} />
      );

    case "pipeline":
      return (
        <PipelineDiagram
          caption={block.caption}
          steps={block.steps}
          {...(block.note ? { note: block.note } : {})}
        />
      );

    case "formula":
      return <FormulaBlock caption={block.caption} expression={block.expression} where={block.where} />;

    case "matrix":
      return (
        <MatrixDiagram
          id={id}
          caption={block.caption}
          rowLabels={block.rowLabels}
          columnLabels={block.columnLabels}
          values={block.values}
          {...(block.lookup ? { lookup: block.lookup } : {})}
          {...(block.note ? { note: block.note } : {})}
        />
      );

    case "related": {
      // Links to an Experiment or Implement page that is not available yet are left out.
      const items = block.items.filter((item) => isHrefAvailable(item.href));
      if (items.length === 0) return null;
      return (
        <nav aria-label="Try it yourself" className="flex flex-col gap-2 rounded-2xl border border-line px-4 py-3">
          <p className="text-sm font-medium text-fg">Try it yourself</p>
          <ul className="flex flex-wrap gap-2">
            {items.map((item) => (
              <li key={item.href}>
                <Link
                  href={item.href}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-line px-2.5 py-1 text-sm text-blue-300 hover:border-accent focus-visible:outline-2 focus-visible:outline-accent"
                >
                  <span className="text-xs text-muted">{item.kind === "experiment" ? "Experiment" : "Implement"}</span>
                  {item.label} →
                </Link>
              </li>
            ))}
          </ul>
        </nav>
      );
    }

    case "vectors":
      return (
        <VectorPlot
          id={id}
          caption={block.caption}
          axisLabels={block.axisLabels}
          points={block.points}
          {...(block.fromOrigin ? { fromOrigin: true } : {})}
          {...(block.arrows ? { arrows: block.arrows } : {})}
          {...(block.angle ? { angle: block.angle } : {})}
          {...(block.note ? { note: block.note } : {})}
        />
      );

    case "heatmap":
      return (
        <HeatmapDiagram
          id={id}
          caption={block.caption}
          rowAxis={block.rowAxis}
          columnAxis={block.columnAxis}
          rowLabels={block.rowLabels}
          columnLabels={block.columnLabels}
          values={block.values}
          range={block.range}
          {...(block.note ? { note: block.note } : {})}
        />
      );

    case "series":
      return (
        <SeriesChart
          id={id}
          caption={block.caption}
          xLabel={block.xLabel}
          yLabel={block.yLabel}
          x={block.x}
          series={block.series}
          {...(block.yRange ? { yRange: block.yRange } : {})}
          {...(block.note ? { note: block.note } : {})}
        />
      );

    case "check":
      return (
        <section aria-label="Check your understanding" className="flex flex-col gap-3 rounded-2xl border border-line p-4 sm:p-5">
          <p className="text-sm font-medium text-fg">Check your understanding</p>
          <KnowledgeCheck questions={block.questions} />
        </section>
      );
    case "tensor":
      return <TensorFigure id={id} caption={block.caption} tensor={block.tensor} {...(block.note ? { note: block.note } : {})} />;

    case "projection":
      return (
        <ProjectionFigure
          id={id}
          caption={block.caption}
          input={block.input}
          branches={block.branches}
          {...(block.note ? { note: block.note } : {})}
        />
      );

    case "matmul":
      return (
        <MatMulFigure
          id={id}
          caption={block.caption}
          left={block.left}
          right={block.right}
          result={block.result}
          row={block.row}
          column={block.column}
          working={block.working}
          {...(block.note ? { note: block.note } : {})}
        />
      );

    case "softmax":
      return (
        <SoftmaxFigure
          id={id}
          caption={block.caption}
          labels={block.labels}
          scores={block.scores}
          max={block.max}
          shifted={block.shifted}
          exponentials={block.exponentials}
          total={block.total}
          weights={block.weights}
          {...(block.note ? { note: block.note } : {})}
        />
      );

    case "contributions":
      return (
        <ContributionsFigure
          id={id}
          caption={block.caption}
          query={block.query}
          keys={block.keys}
          weights={block.weights}
          values={block.values}
          contributions={block.contributions}
          output={block.output}
          {...(block.note ? { note: block.note } : {})}
        />
      );

    case "mask":
      return (
        <MaskFigure
          id={id}
          caption={block.caption}
          rowLabels={block.rowLabels}
          columnLabels={block.columnLabels}
          allowed={block.allowed}
          {...(block.note ? { note: block.note } : {})}
        />
      );

    case "attention":
      return (
        <AttentionMap
          id={id}
          caption={block.caption}
          rowLabels={block.rowLabels}
          columnLabels={block.columnLabels}
          weights={block.weights}
          {...(block.allowed ? { allowed: block.allowed } : {})}
          {...(block.note ? { note: block.note } : {})}
        />
      );

    case "tokenFocus":
      return <TokenFocus caption={block.caption} variants={block.variants} note={block.note} />;

    case "multiHead":
      return <MultiHeadFigureView figure={block.figure} />;

    case "llm":
      return <LlmFigureView figure={block.figure} />;

    case "tokenization":
      return <TokenizationFigureView figure={block.figure} />;

    case "prompting":
      // Static figures: rendered on the server, no client chunk.
      return <PromptingFigure figure={block.figure} />;
  }
}
