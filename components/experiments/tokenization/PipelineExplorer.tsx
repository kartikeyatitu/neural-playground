import type { ReactNode } from "react";
import {
  NORMALIZATION_LABELS,
  PIPELINE_STAGES,
  PRE_TOKENIZATION_LABELS,
  type PipelineStageId,
} from "@/content/experiments/tokenization/lab-content";
import type { TokenizationResult } from "@/lib/tokenization/types";
import { codePointsOf, showWhitespace } from "@/lib/tokenization/unicode";
import { Panel } from "./Panel";
import { CodeText, PlainChip, SubHeading } from "./lab-ui";

interface PipelineExplorerProps {
  result: TokenizationResult;
  stage: PipelineStageId;
  onSelectStage: (stage: PipelineStageId) => void;
}

const DETAIL_ID = "pipeline-stage-detail";
const MAX_CHIPS = 60;

function stageSummary(stage: PipelineStageId, result: TokenizationResult): string {
  switch (stage) {
    case "raw":
      return `${codePointsOf(result.input).length} characters`;
    case "normalization":
      return result.normalized === result.input ? "No change" : "Text changed";
    case "pre-tokenization":
      return `${result.preTokens.length} ${result.preTokens.length === 1 ? "chunk" : "chunks"}`;
    case "model":
      return result.config.label;
    case "tokens":
      return `${result.tokens.length} ${result.tokens.length === 1 ? "token" : "tokens"}`;
    case "ids":
      return `${result.tokens.length} IDs`;
  }
}

function ChipRow({ items, label }: { items: readonly ReactNode[]; label: string }) {
  return (
    <div className="flex flex-col gap-1">
      <ul aria-label={label} className="flex flex-wrap gap-1.5">
        {items.slice(0, MAX_CHIPS).map((item, index) => (
          <li key={index}>{item}</li>
        ))}
      </ul>
      {items.length > MAX_CHIPS && <p className="text-xs text-muted">…and {items.length - MAX_CHIPS} more</p>}
    </div>
  );
}

function InputOutput({ input, output }: { input: ReactNode; output: ReactNode }) {
  return (
    <div className="grid gap-3 md:grid-cols-[minmax(0,1fr)_auto_minmax(0,1fr)] md:items-start">
      <div className="flex min-w-0 flex-col gap-1.5">
        <p className="text-xs font-medium tracking-wide text-muted uppercase">Input</p>
        {input}
      </div>
      <span aria-hidden="true" className="hidden pt-6 text-muted md:block">
        →
      </span>
      <div className="flex min-w-0 flex-col gap-1.5">
        <p className="text-xs font-medium tracking-wide text-muted uppercase">Output</p>
        {output}
      </div>
    </div>
  );
}

/** What this stage did to the learner's own text. */
function StageExample({ stage, result }: { stage: PipelineStageId; result: TokenizationResult }) {
  const chunkChips = result.preTokens.map((chunk, index) => <PlainChip key={index} text={chunk} />);
  const tokenChips = result.tokens.map((token, index) => (
    <PlainChip key={index} text={token.display} tone={token.kind === "unknown" ? "unknown" : "neutral"} />
  ));

  switch (stage) {
    case "raw":
      return <CodeText>{showWhitespace(result.input)}</CodeText>;
    case "normalization":
      return (
        <div className="flex flex-col gap-2">
          <p className="text-sm text-muted">{NORMALIZATION_LABELS[result.config.normalization]}</p>
          <InputOutput
            input={<CodeText>{showWhitespace(result.input)}</CodeText>}
            output={<CodeText>{showWhitespace(result.normalized)}</CodeText>}
          />
          {result.normalized === result.input && <p className="text-xs text-muted">No change for this text.</p>}
        </div>
      );
    case "pre-tokenization":
      return (
        <div className="flex flex-col gap-2">
          <p className="text-sm text-muted">{PRE_TOKENIZATION_LABELS[result.config.preTokenization]}</p>
          <InputOutput
            input={<CodeText>{showWhitespace(result.normalized)}</CodeText>}
            output={<ChipRow items={chunkChips} label="Chunks" />}
          />
        </div>
      );
    case "model": {
      const shown = result.preTokens.slice(0, 6);
      return (
        <ul aria-label="Chunks and their tokens" className="flex flex-col gap-2">
          {shown.map((chunk, chunkIndex) => (
            <li key={chunkIndex} className="flex flex-wrap items-center gap-2">
              <PlainChip text={chunk} tone="muted" />
              <span aria-hidden="true" className="text-muted">
                →
              </span>
              <span className="sr-only">becomes</span>
              {result.tokens
                .filter((token) => token.chunkIndex === chunkIndex)
                .map((token, index) => (
                  <PlainChip key={index} text={token.display} tone={token.kind === "unknown" ? "unknown" : "accent"} />
                ))}
            </li>
          ))}
          {result.preTokens.length > shown.length && (
            <li className="text-xs text-muted">…and {result.preTokens.length - shown.length} more chunks</li>
          )}
        </ul>
      );
    }
    case "tokens":
      return <ChipRow items={tokenChips} label="Tokens" />;
    case "ids":
      return (
        <InputOutput
          input={<ChipRow items={tokenChips} label="Tokens" />}
          output={<CodeText>[{result.tokens.map((token) => token.id).join(", ")}]</CodeText>}
        />
      );
  }
}

/**
 * The six pipeline stages as connected, selectable steps. Selecting a stage shows what it
 * does, why it exists, and what it did to the current text.
 */
export function PipelineExplorer({ result, stage, onSelectStage }: PipelineExplorerProps) {
  const info = PIPELINE_STAGES.find((item) => item.id === stage) ?? PIPELINE_STAGES[0];

  return (
    <Panel
      title="Tokenization pipeline"
      headingId="lab-pipeline-heading"
      description="Select a stage to see what it does to your text. Real tokenizers differ at several stages."
    >
      <ol className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
        {PIPELINE_STAGES.map((item, index) => {
          const selected = item.id === stage;
          const isLast = index === PIPELINE_STAGES.length - 1;
          return (
            <li key={item.id} className="relative flex">
              <button
                type="button"
                aria-pressed={selected}
                aria-controls={DETAIL_ID}
                onClick={() => onSelectStage(item.id)}
                className={`flex w-full flex-col items-start gap-1 rounded-xl border px-3 py-2.5 text-left focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent ${
                  selected ? "border-accent bg-accent/10" : "border-line bg-canvas/40 hover:bg-canvas"
                }`}
              >
                <span
                  className={`flex size-6 items-center justify-center rounded-full border font-mono text-xs ${
                    selected ? "border-accent bg-accent text-white" : "border-line text-blue-300"
                  }`}
                >
                  {index + 1}
                </span>
                <span className="text-sm font-medium text-fg">{item.title}</span>
                <span className="text-xs text-muted">{stageSummary(item.id, result)}</span>
              </button>
              {!isLast && (
                <span
                  aria-hidden="true"
                  className="absolute top-1/2 -right-3 z-10 hidden -translate-y-1/2 text-muted lg:block"
                >
                  →
                </span>
              )}
            </li>
          );
        })}
      </ol>

      {info && (
        <div id={DETAIL_ID} className="flex flex-col gap-4 rounded-xl border border-line bg-canvas/40 p-4">
          <SubHeading>
            Stage {PIPELINE_STAGES.indexOf(info) + 1}: {info.title}
          </SubHeading>
          <dl className="grid gap-3 text-sm leading-6 md:grid-cols-3">
            <div>
              <dt className="font-medium text-fg">What happens</dt>
              <dd className="text-muted">{info.what}</dd>
            </div>
            <div>
              <dt className="font-medium text-fg">Why it is needed</dt>
              <dd className="text-muted">{info.why}</dd>
            </div>
            <div>
              <dt className="font-medium text-fg">Effect on the result</dt>
              <dd className="text-muted">{info.effect}</dd>
            </div>
          </dl>

          <div className="flex flex-col gap-2 border-t border-line pt-3">
            <p className="text-sm font-medium text-fg">With your text ({result.config.label})</p>
            {result.input.length === 0 ? (
              <p className="text-sm text-muted">Run the lab with some text to see this stage’s output.</p>
            ) : (
              <StageExample stage={info.id} result={result} />
            )}
          </div>

          <div className="flex flex-col gap-1 border-t border-line pt-3">
            <p className="text-sm font-medium text-fg">Varies between tokenizers</p>
            <ul className="flex list-disc flex-col gap-1 pl-5 text-sm leading-6 text-muted">
              {info.variations.map((variation) => (
                <li key={variation}>{variation}</li>
              ))}
            </ul>
          </div>
        </div>
      )}
    </Panel>
  );
}
