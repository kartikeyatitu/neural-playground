"use client";

import { Fragment, useState, type ReactNode } from "react";
import { ROLE_STYLE, formatCell } from "@/components/attention/format";
import type { TensorData } from "@/content/lessons/types";
import { AttentionError } from "@/lib/attention/errors";
import { validateMultiHeadConfig, type ResolvedMultiHeadConfig } from "@/lib/attention/multi-head";
import { DIMENSION_STYLES, headStyle, type DimensionName } from "../palette";
import { DimensionLegend, GroupedTensor, type Axis, MathText, MhFigure, PlayerControls, Scroll, Shape, ToggleGroup, usePlayer } from "../ui";

const optional = (note?: string) => (note ? { note } : {});
const digitsOf = (t: TensorData) => t.digits ?? 2;

// ── Choose d_model and h ──────────────────────────────────────────────────────

export function DimensionsFigure({
  caption,
  modelSizes,
  headCounts,
  sequenceLength,
  note,
}: {
  caption: string;
  modelSizes: readonly number[];
  headCounts: readonly number[];
  sequenceLength: number;
  note?: string;
}) {
  const [dModel, setDModel] = useState(modelSizes[0] ?? 8);
  const [heads, setHeads] = useState(headCounts[1] ?? 2);
  let config: ResolvedMultiHeadConfig | null = null;
  let problem = "";
  try {
    config = validateMultiHeadConfig({ dModel, heads });
  } catch (error) {
    problem = error instanceof AttentionError ? error.message : "This configuration is not valid.";
  }
  const n = sequenceLength;

  return (
    <MhFigure caption={caption} {...optional(note)}>
      <div className="flex flex-col gap-2">
        <ToggleGroup label="d_model" options={modelSizes.map((d) => ({ label: String(d), value: d }))} value={dModel} onChange={setDModel} />
        <ToggleGroup label="heads h" options={headCounts.map((h) => ({ label: String(h), value: h }))} value={heads} onChange={setHeads} />
      </div>
      <div aria-live="polite" className="flex flex-col gap-3">
        {config ? (
          <>
            <p className="text-sm text-muted">
              <MathText text="d_k = d_v = d_model / h" /> = {dModel} / {heads} = <span className="font-mono font-semibold text-fg">{config.dK}</span>. The {dModel} projected
              features are divided among {heads} {heads === 1 ? "head" : "heads"}:
            </p>
            <div className="flex h-8 w-full overflow-hidden rounded-lg border border-line" role="img" aria-label={`${heads} blocks of ${config.dK} columns`}>
              {Array.from({ length: heads }, (_, h) => (
                <span key={h} className="flex items-center justify-center border-r border-canvas font-mono text-[10px] text-canvas last:border-r-0" style={{ flex: 1, backgroundColor: headStyle(h).hex }}>
                  {heads <= 16 ? config.dK : ""}
                </span>
              ))}
            </div>
            <ShapeTable
              rows={[
                ["Input X", ["n", "dModel"], [n, dModel]],
                ["One head's Q_i, K_i", ["n", "dK"], [n, config.dK]],
                ["One head's V_i and output", ["n", "dV"], [n, config.dV]],
                ["One head's scores S_i", ["n", "n"], [n, n]],
                ["Concat of all heads", ["n", ["heads", "dV"]], [n, heads * config.dV]],
                ["Output after W^O", ["n", "dModel"], [n, dModel]],
              ]}
            />
          </>
        ) : (
          <p className="rounded-xl border border-red-400/60 bg-red-400/10 p-3 text-sm text-fg">
            <span className="font-semibold">Not a valid configuration.</span> {problem}
          </p>
        )}
      </div>
    </MhFigure>
  );
}

function ShapeTable({ rows }: { rows: readonly (readonly [string, readonly Axis[], readonly number[]])[] }) {
  return (
    <table className="w-full max-w-xl border-collapse text-sm">
      <caption className="sr-only">Tensor shapes</caption>
      <tbody>
        {rows.map(([name, dims, values]) => (
          <tr key={name} className="border-b border-line last:border-b-0">
            <th scope="row" className="py-1.5 pr-3 text-left font-normal text-muted">
              <MathText text={name} />
            </th>
            <td className="py-1.5 pr-3">
              <Shape dims={dims} />
            </td>
            <td className="whitespace-nowrap py-1.5 text-right font-mono text-xs text-fg">[{values.join(" × ")}]</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

// ── Tensors drawn to scale ────────────────────────────────────────────────────

/** A tensor as a block of rows × columns squares; colour shows what its columns are (d_model, d_k, …). */
export function TensorBlock({ rows, columns, dim, label, cell, split = 1 }: { rows: number; columns: number; dim: DimensionName | "n"; label: string; cell: number; split?: number }) {
  const hex = DIMENSION_STYLES[dim].hex;
  const blockWidth = columns / split;
  return (
    <span className="flex shrink-0 flex-col items-center gap-1">
      <span className="flex" role="img" aria-label={`${label.replaceAll("_", " ")}: ${rows} by ${columns}`}>
        {Array.from({ length: split }, (_, s) => (
          <span
            key={s}
            className="block rounded-[3px]"
            style={{
              width: blockWidth * cell,
              height: rows * cell,
              backgroundColor: `${split > 1 ? headStyle(s).hex : hex}38`,
              border: `1.5px solid ${split > 1 ? headStyle(s).hex : hex}`,
              backgroundImage: `linear-gradient(to right, ${hex}30 1px, transparent 1px), linear-gradient(to bottom, ${hex}30 1px, transparent 1px)`,
              backgroundSize: `${cell}px ${cell}px`,
            }}
          />
        ))}
      </span>
      <span className="whitespace-nowrap font-mono text-[10px] text-muted">
        <MathText text={label} /> {rows}×{columns}
      </span>
    </span>
  );
}

export function ShapeFlowFigure({
  caption,
  sequenceLength: n,
  dModel,
  heads,
  dK,
  dV,
  note,
}: {
  caption: string;
  sequenceLength: number;
  dModel: number;
  heads: number;
  dK: number;
  dV: number;
  note?: string;
}) {
  const cell = 9;
  const perHead = (label: string, columns: number, dim: DimensionName) => (
    <span className="flex gap-2">
      {Array.from({ length: heads }, (_, h) => (
        <TensorBlock key={h} rows={n} columns={columns} dim={dim} label={`${label}_${h + 1}`} cell={cell} />
      ))}
    </span>
  );
  const steps: readonly { label: string; shape: readonly Axis[]; block: ReactNode }[] = [
    { label: "X", shape: ["n", "dModel"], block: <TensorBlock rows={n} columns={dModel} dim="dModel" label="X" cell={cell} /> },
    { label: "X·W_Q (packed)", shape: ["n", ["heads", "dK"]], block: <TensorBlock rows={n} columns={heads * dK} dim="dK" label="Q" cell={cell} split={heads} /> },
    { label: "split", shape: ["n", "dK"], block: perHead("Q", dK, "dK") },
    { label: "S_i = Q_i·K_i^T", shape: ["n", "n"], block: perHead("S", n, "n") },
    { label: "head_i = A_i·V_i", shape: ["n", "dV"], block: perHead("head", dV, "dV") },
    { label: "Concat", shape: ["n", ["heads", "dV"]], block: <TensorBlock rows={n} columns={heads * dV} dim="dV" label="Concat" cell={cell} split={heads} /> },
    { label: "· W^O", shape: ["n", "dModel"], block: <TensorBlock rows={n} columns={dModel} dim="dModel" label="output" cell={cell} /> },
  ];
  return (
    <MhFigure caption={caption} {...optional(note)}>
      <ol className="flex flex-wrap items-end gap-x-2 gap-y-4">
        {steps.map((step, i) => (
          <Fragment key={step.label}>
            {i > 0 && (
              <span aria-hidden="true" className="self-center text-muted">
                →
              </span>
            )}
            <li className="flex flex-col items-center gap-1.5">
              {step.block}
              <span className="whitespace-nowrap text-[11px] text-fg">
                <MathText text={step.label} />
              </span>
              <Shape dims={step.shape} />
            </li>
          </Fragment>
        ))}
      </ol>
      <DimensionLegend names={["n", "dModel", "heads", "dK", "dV"]} />
      <p className="text-xs text-muted">One square per number, drawn to scale. Split blocks are outlined in each head&rsquo;s colour.</p>
    </MhFigure>
  );
}

// ── One token's vector through one head's projections ─────────────────────────

type Role = "query" | "key" | "value";

export function HeadProjectionsFigure({
  caption,
  input,
  heads,
  note,
}: {
  caption: string;
  input: TensorData;
  heads: readonly { wq: TensorData; wk: TensorData; wv: TensorData; query: TensorData; key: TensorData; value: TensorData }[];
  note?: string;
}) {
  const [head, setHead] = useState(0);
  const [token, setToken] = useState(0);
  const data = heads[head];
  if (!data) return null;
  const x = input.values[token] ?? [];
  const branches = [
    { role: "query" as const, weight: data.wq, output: data.query },
    { role: "key" as const, weight: data.wk, output: data.key },
    { role: "value" as const, weight: data.wv, output: data.value },
  ];
  return (
    <MhFigure caption={caption} {...optional(note)}>
      <div className="flex flex-wrap gap-4">
        <ToggleGroup label="Head" options={heads.map((_, h) => ({ label: headStyle(h).name, value: h, swatch: headStyle(h).hex }))} value={head} onChange={setHead} />
        <ToggleGroup label="Token" options={input.rowLabels.map((label, i) => ({ label, value: i }))} value={token} onChange={setToken} />
      </div>
      <p className="text-xs text-muted">
        The token&rsquo;s vector x (all {x.length} numbers) meets every column of the head&rsquo;s matrix: output j = Σ x<sub>r</sub>·W[r][j]. Lit cells are the terms that are
        not zero.
      </p>
      <div className="flex flex-wrap gap-4">
        {branches.map((branch) => (
          <ProjectionFlow key={branch.role} role={branch.role} head={head} x={x} xDigits={digitsOf(input)} xName={`x[${input.rowLabels[token]}]`} weight={branch.weight} output={branch.output.values[token] ?? []} outputName={`${branch.output.name}[${input.rowLabels[token]}]`} />
        ))}
      </div>
      <details className="rounded-xl border border-line p-3">
        <summary className="cursor-pointer text-sm text-fg">All matrices for {headStyle(head).name} (every number)</summary>
        <div className="mt-3 flex flex-col gap-4">
          <Scroll label="The input X">
            <GroupedTensor tensor={input} highlightRow={token} />
          </Scroll>
          {branches.map((branch) => (
            <Scroll key={branch.role} label={`${branch.weight.name} and ${branch.output.name}`}>
              <div className="flex items-start gap-3">
                <GroupedTensor tensor={branch.weight} headOffset={head} nameClass={ROLE_STYLE[branch.role].text} />
                <span aria-hidden="true" className="self-center text-muted">
                  →
                </span>
                <GroupedTensor tensor={branch.output} headOffset={head} nameClass={ROLE_STYLE[branch.role].text} highlightRow={token} />
              </div>
            </Scroll>
          ))}
        </div>
      </details>
    </MhFigure>
  );
}

function ProjectionFlow({
  role,
  head,
  x,
  xDigits,
  xName,
  weight,
  output,
  outputName,
}: {
  role: Role;
  head: number;
  x: readonly number[];
  xDigits: number;
  xName: string;
  weight: TensorData;
  output: readonly number[];
  outputName: string;
}) {
  const style = ROLE_STYLE[role];
  const cellClass = "h-6 w-7 text-center font-mono text-[11px] tabular-nums";
  return (
    <section className={`flex shrink-0 flex-col gap-1 rounded-xl border p-2.5 ${style.border}`} aria-label={`${style.label} projection for ${headStyle(head).name}`}>
      <h4 className={`text-xs font-medium ${style.text}`}>
        {style.label}: x · <MathText text={weight.name} />
      </h4>
      <table className="border-separate border-spacing-0.5">
        <caption className="sr-only">
          {xName} next to the rows of {weight.name}; the bottom row is {outputName}
        </caption>
        <thead>
          <tr>
            <th scope="col" className="text-[10px] font-normal text-muted">
              x
            </th>
            <td aria-hidden="true" />
            {weight.columnLabels.map((label) => (
              <th key={label} scope="col" className="text-[10px] font-normal text-muted">
                {label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {weight.values.map((row, r) => (
            <tr key={r}>
              <th scope="row" className={`${cellClass} rounded ${x[r] !== 0 ? "bg-fg/15 font-semibold text-fg" : "font-normal text-muted"}`}>
                {formatCell(x[r] ?? 0, xDigits)}
              </th>
              <td aria-hidden="true" className="w-2 text-center text-[10px] text-muted">
                ·
              </td>
              {row.map((w, j) => {
                const contributes = w !== 0 && (x[r] ?? 0) !== 0;
                return (
                  <td key={j} className={`${cellClass} rounded ${contributes ? "font-semibold text-canvas" : w !== 0 ? "text-fg" : "text-muted/60"}`} style={contributes ? { backgroundColor: headStyle(head).hex } : undefined}>
                    {formatCell(w, digitsOf(weight))}
                  </td>
                );
              })}
            </tr>
          ))}
          <tr>
            <th scope="row" className={`pt-1 text-[10px] font-normal ${style.text}`}>
              =
            </th>
            <td aria-hidden="true" />
            {output.map((v, j) => (
              <td key={j} className={`${cellClass} rounded border ${style.border} font-semibold text-fg`}>
                {formatCell(v, xDigits)}
              </td>
            ))}
          </tr>
        </tbody>
      </table>
      <p className="font-mono text-[10px] text-muted">
        <MathText text={outputName} />
      </p>
    </section>
  );
}

// ── One entry of a product, multiplication by multiplication ─────────────────

export function MatmulStepsFigure({
  caption,
  left,
  right,
  result,
  terms,
  partialSums,
  initialCell,
  note,
}: {
  caption: string;
  left: TensorData;
  right: TensorData;
  result: TensorData;
  terms: readonly (readonly (readonly number[])[])[];
  partialSums: readonly (readonly (readonly number[])[])[];
  initialCell?: readonly [number, number];
  note?: string;
}) {
  const [row, setRow] = useState(initialCell?.[0] ?? 0);
  const [column, setColumn] = useState(initialCell?.[1] ?? 0);
  const width = left.values[0]?.length ?? 0;
  // Steps 0 … width−1 show one product each; the last step shows the library's total.
  const player = usePlayer(width + 1, 900);
  const k = Math.min(player.step, width - 1);
  const done = player.step >= width;
  const cellTerms = terms[row]?.[column] ?? [];
  const sums = partialSums[row]?.[column] ?? [];
  const total = result.values[row]?.[column] ?? 0;
  const a = (i: number) => formatCell(left.values[row]?.[i] ?? 0, digitsOf(left));
  const b = (i: number) => formatCell(right.values[i]?.[column] ?? 0, digitsOf(right));
  const resultDigits = digitsOf(result);

  return (
    <MhFigure caption={caption} {...optional(note)}>
      <div className="flex flex-col gap-2">
        <ToggleGroup
          label="Row (token)"
          options={left.rowLabels.map((label, i) => ({ label, value: i }))}
          value={row}
          onChange={(value) => {
            setRow(value);
            player.reset();
          }}
        />
        <ToggleGroup
          label="Column"
          options={right.columnLabels.map((label, j) => ({ label, value: j }))}
          value={column}
          onChange={(value) => {
            setColumn(value);
            player.reset();
          }}
        />
      </div>
      <PlayerControls
        player={player}
        label="Multiplication"
        stepLabel={done ? `sum of all ${width} products = ${formatCell(total, resultDigits)}` : `term ${k + 1}: ${a(k)} × ${b(k)} = ${formatCell(cellTerms[k] ?? 0, resultDigits)}; running sum ${formatCell(sums[k] ?? 0, resultDigits)}`}
      />
      {/* Stacked on narrow screens, side by side from sm; each matrix keeps its full width and scrolls inside its own region if needed. */}
      <div className="flex flex-col items-start gap-2 sm:flex-row sm:items-center sm:gap-3">
        <Scroll label={`${left.name}, row ${left.rowLabels[row]} highlighted`}>
          <GroupedTensor tensor={left} highlightRow={row} highlightCell={[row, k]} />
        </Scroll>
        <span aria-hidden="true" className="text-muted">
          ×
        </span>
        <Scroll label={`${right.name}, column ${right.columnLabels[column]} highlighted`}>
          <GroupedTensor tensor={right} highlightColumn={column} highlightCell={[k, column]} />
        </Scroll>
        <span aria-hidden="true" className="text-muted">
          =
        </span>
        <Scroll label={`${result.name}, the target cell highlighted`}>
          <GroupedTensor tensor={result} highlightCell={[row, column]} />
        </Scroll>
      </div>
      <div className="flex flex-col gap-1 font-mono text-xs leading-6 text-muted">
        <p className="break-words">
          <MathText text={`${result.name}[${left.rowLabels[row]}, ${right.columnLabels[column]}]`} /> ={" "}
          {Array.from({ length: done ? width : k + 1 }, (_, i) => (
            <span key={i} className={i === k && !done ? "rounded bg-accent/25 px-0.5 font-semibold text-fg" : ""}>
              {i > 0 && " + "}
              {a(i)}·{b(i)}
            </span>
          ))}
          {done && <span className="font-semibold text-fg"> = {formatCell(total, resultDigits)}</span>}
        </p>
        <p>
          running sum after term {done ? width : k + 1}: <span className="font-semibold text-fg">{formatCell(done ? total : (sums[k] ?? 0), resultDigits)}</span>
        </p>
      </div>
    </MhFigure>
  );
}
