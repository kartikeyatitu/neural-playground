/**
 * Static attention figures for lessons (server components, no client JavaScript). Every number
 * they show arrives as data computed by lib/attention; nothing is calculated here.
 */
import type { ReactNode } from "react";
import type { TensorData } from "@/content/lessons/types";
import { Figure } from "./Figure";
import { ROLE_STYLE, formatCell, percent, shapeLabel } from "./format";
import { TensorTable } from "./TensorTable";

/** A scroll frame for content that may be wider than a phone screen; focusable so keyboards can scroll it. */
function ScrollFrame({ labelledBy, children }: { labelledBy: string; children: ReactNode }) {
  return (
    <div
      role="region"
      aria-labelledby={labelledBy}
      tabIndex={0}
      className="-mx-1 overflow-x-auto px-1 pb-1 focus-visible:outline-2 focus-visible:outline-accent"
    >
      {children}
    </div>
  );
}

const Operator = ({ symbol }: { symbol: string }) => (
  <span aria-hidden="true" className="self-center px-1 font-mono text-lg text-muted">
    {symbol}
  </span>
);

export function TensorFigure({ id, caption, tensor, note }: { id: string; caption: string; tensor: TensorData; note?: string }) {
  const captionId = `${id}-caption`;
  return (
    <Figure caption={caption} captionId={captionId} {...(note ? { note } : {})}>
      <ScrollFrame labelledBy={captionId}>
        <TensorTable tensor={tensor} />
      </ScrollFrame>
    </Figure>
  );
}

interface ProjectionFigureProps {
  id: string;
  caption: string;
  input: TensorData;
  branches: readonly { role: "query" | "key" | "value"; weight: TensorData; output: TensorData }[];
  note?: string;
}

/** X branching into separate learned projections, one lane per role, with every shape shown. */
export function ProjectionFigure({ id, caption, input, branches, note }: ProjectionFigureProps) {
  const captionId = `${id}-caption`;
  return (
    <Figure caption={caption} captionId={captionId} {...(note ? { note } : {})}>
      <ScrollFrame labelledBy={captionId}>
        <div className="flex flex-col gap-4">
          <div className="flex flex-col gap-1">
            <p className="text-xs font-medium tracking-wide text-muted uppercase">The same input for all three</p>
            <TensorTable tensor={input} />
          </div>
          <ol className="flex flex-col gap-3">
            {branches.map((branch) => {
              const style = ROLE_STYLE[branch.role];
              return (
                <li key={branch.role} className={`flex flex-col gap-2 border-l-4 py-1 pl-3 ${style.border}`}>
                  <p className="text-sm">
                    <span className={`font-semibold ${style.text}`}>{style.label} projection</span>{" "}
                    <span className="font-mono text-xs text-muted">
                      {branch.output.name} = {input.name} · {branch.weight.name}: {shapeLabel(input.values)} · {shapeLabel(branch.weight.values)} →{" "}
                      {shapeLabel(branch.output.values)}
                    </span>
                  </p>
                  <div className="flex flex-wrap items-start gap-x-2 gap-y-3">
                    <span className="self-center font-mono text-sm text-muted">{input.name}</span>
                    <Operator symbol="·" />
                    <TensorTable tensor={branch.weight} role={branch.role} />
                    <Operator symbol="=" />
                    <TensorTable tensor={branch.output} role={branch.role} />
                  </div>
                </li>
              );
            })}
          </ol>
        </div>
      </ScrollFrame>
    </Figure>
  );
}

interface MatMulFigureProps {
  id: string;
  caption: string;
  left: TensorData;
  right: TensorData;
  result: TensorData;
  row: number;
  column: number;
  working: string;
  note?: string;
}

/** A matrix product with one row, one column and the cell they produce highlighted, plus its arithmetic. */
export function MatMulFigure({ id, caption, left, right, result, row, column, working, note }: MatMulFigureProps) {
  const captionId = `${id}-caption`;
  return (
    <Figure caption={caption} captionId={captionId} {...(note ? { note } : {})}>
      <ScrollFrame labelledBy={captionId}>
        <div className="flex flex-wrap items-start gap-x-2 gap-y-3">
          <TensorTable tensor={left} highlightRow={row} />
          <Operator symbol="·" />
          <TensorTable tensor={right} highlightColumn={column} />
          <Operator symbol="=" />
          <TensorTable tensor={result} highlightRow={row} highlightColumn={column} />
        </div>
      </ScrollFrame>
      <p className="rounded-xl bg-canvas px-3 py-2 font-mono text-xs leading-6 break-words text-blue-300 sm:text-sm">{working}</p>
    </Figure>
  );
}

interface SoftmaxFigureProps {
  id: string;
  caption: string;
  labels: readonly string[];
  scores: readonly number[];
  max: number;
  shifted: readonly number[];
  exponentials: readonly number[];
  total: number;
  weights: readonly number[];
  note?: string;
}

/** Softmax of one row, one step per table row, with the weights also drawn as bars. */
export function SoftmaxFigure({ id, caption, labels, scores, max, shifted, exponentials, total, weights, note }: SoftmaxFigureProps) {
  const captionId = `${id}-caption`;
  const steps: { label: string; values: readonly number[]; digits: number }[] = [
    { label: "score x", values: scores, digits: 2 },
    { label: `x − max (max = ${formatCell(max)})`, values: shifted, digits: 2 },
    { label: "exp(x − max)", values: exponentials, digits: 4 },
    { label: `÷ total (${formatCell(total, 4)}) = weight`, values: weights, digits: 4 },
  ];
  return (
    <Figure caption={caption} captionId={captionId} {...(note ? { note } : {})}>
      <ScrollFrame labelledBy={captionId}>
        <table className="w-full min-w-max border-collapse text-right font-mono text-xs sm:text-sm">
          <thead>
            <tr>
              <th scope="col" className="px-2 py-1.5 text-left font-sans font-medium text-fg">
                Step
              </th>
              {labels.map((label, i) => (
                <th key={i} scope="col" className="px-2 py-1.5 font-medium text-muted">
                  {label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {steps.map((step, s) => (
              <tr key={step.label} className={`border-t border-line ${s === steps.length - 1 ? "text-fg" : "text-fg/85"}`}>
                <th scope="row" className="px-2 py-1.5 text-left font-sans text-xs font-normal text-muted">
                  {step.label}
                </th>
                {step.values.map((value, i) => (
                  <td key={i} className={`px-2 py-1.5 tabular-nums ${s === steps.length - 1 ? "font-semibold" : ""}`}>
                    {formatCell(value, step.digits)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </ScrollFrame>
      <ul aria-label="Weights as bars" className="flex flex-col gap-1.5">
        {weights.map((weight, i) => (
          <li key={i} className="grid grid-cols-[3rem_minmax(0,1fr)_3.5rem] items-center gap-2 text-xs">
            <span className="font-mono text-muted">{labels[i]}</span>
            <span className="h-2.5 rounded-full bg-canvas" aria-hidden="true">
              <span className="block h-full rounded-full bg-accent" style={{ width: `${weight * 100}%` }} />
            </span>
            <span className="text-right font-mono text-fg">{percent(weight)}</span>
          </li>
        ))}
      </ul>
    </Figure>
  );
}

interface ContributionsFigureProps {
  id: string;
  caption: string;
  query: string;
  keys: readonly string[];
  weights: readonly number[];
  values: readonly (readonly number[])[];
  contributions: readonly (readonly number[])[];
  output: readonly number[];
  note?: string;
}

/** A vector for display; whole numbers without decimals, others to `digits` places. */
const vector = (values: readonly number[], digits = 4) =>
  `[${values.map((v) => formatCell(v, Number.isInteger(v) ? 0 : digits)).join(", ")}]`;

/** One query's output: each key's weight times its value row, then the sum. */
export function ContributionsFigure({ id, caption, query, keys, weights, values, contributions, output, note }: ContributionsFigureProps) {
  const captionId = `${id}-caption`;
  return (
    <Figure caption={caption} captionId={captionId} {...(note ? { note } : {})}>
      <ScrollFrame labelledBy={captionId}>
        <table className="w-full min-w-max border-collapse text-right font-mono text-xs sm:text-sm">
          <thead>
            <tr className="text-muted">
              <th scope="col" className="px-2 py-1.5 text-left font-sans font-medium text-fg">
                Key
              </th>
              <th scope="col" className="px-2 py-1.5 font-medium">
                weight w
              </th>
              <th scope="col" className="px-2 py-1.5 font-medium">
                value v
              </th>
              <th scope="col" className="px-2 py-1.5 font-medium">
                w · v
              </th>
            </tr>
          </thead>
          <tbody>
            {keys.map((key, j) => (
              <tr key={j} className="border-t border-line text-fg/85">
                <th scope="row" className="px-2 py-1.5 text-left font-normal text-muted">
                  {key}
                </th>
                <td className="px-2 py-1.5 tabular-nums">{formatCell(weights[j] ?? 0, 4)}</td>
                <td className="px-2 py-1.5 text-violet-300 tabular-nums">{vector(values[j] ?? [], 2)}</td>
                <td className="px-2 py-1.5 tabular-nums">{vector(contributions[j] ?? [])}</td>
              </tr>
            ))}
            <tr className="border-t-2 border-line text-fg">
              <th scope="row" colSpan={3} className="px-2 py-1.5 text-left font-sans text-xs font-medium">
                Output for {query}: the sum of the last column
              </th>
              <td className="px-2 py-1.5 font-semibold tabular-nums">{vector(output)}</td>
            </tr>
          </tbody>
        </table>
      </ScrollFrame>
    </Figure>
  );
}

interface MaskFigureProps {
  id: string;
  caption: string;
  rowLabels: readonly string[];
  columnLabels: readonly string[];
  allowed: readonly (readonly boolean[])[];
  note?: string;
}

/** A mask as a grid: ✓ may attend, ✗ blocked. Symbols and words carry the meaning, colour only repeats it. */
export function MaskFigure({ id, caption, rowLabels, columnLabels, allowed, note }: MaskFigureProps) {
  const captionId = `${id}-caption`;
  return (
    <Figure caption={caption} captionId={captionId} {...(note ? { note } : {})}>
      <ScrollFrame labelledBy={captionId}>
        <table className="border-collapse text-center text-sm">
          <thead>
            <tr>
              <td className="px-2 py-1 text-left text-[11px] text-muted">query ↓ key →</td>
              {columnLabels.map((label, j) => (
                <th key={j} scope="col" className="min-w-10 px-2 py-1 font-mono text-[11px] font-normal text-muted">
                  {label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {allowed.map((row, i) => (
              <tr key={i}>
                <th scope="row" className="px-2 py-1 text-left font-mono text-[11px] font-normal text-muted">
                  {rowLabels[i]}
                </th>
                {row.map((ok, j) => (
                  <td
                    key={j}
                    className={`border border-canvas px-2 py-1.5 font-semibold ${ok ? "bg-emerald-500/15 text-emerald-300" : "bg-rose-500/10 text-rose-300"}`}
                  >
                    <span aria-hidden="true">{ok ? "✓" : "✗"}</span>
                    <span className="sr-only">{ok ? "allowed" : "blocked"}</span>
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </ScrollFrame>
      <p className="text-xs text-muted">
        <span className="text-emerald-300">✓</span> the query may attend to this key ·{" "}
        <span className="text-rose-300">✗</span> blocked: its score becomes −∞ before softmax, so its weight is 0
      </p>
    </Figure>
  );
}
