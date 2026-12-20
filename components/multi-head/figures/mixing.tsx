"use client";

import { useState } from "react";
import { formatCell } from "@/components/attention/format";
import type { RopeHeadData } from "@/content/multi-head-attention/figure-types";
import type { TensorData } from "@/content/lessons/types";
import { headStyle } from "../palette";
import { HeadName, MathText, MhFigure, PlayerControls, Scroll, ToggleGroup, usePlayer } from "../ui";

const optional = (note?: string) => (note ? { note } : {});
const big = (value: number) => value.toLocaleString("en-US");
const number = (v: number, digits = 2) => formatCell(v, Number.isInteger(v) ? 0 : digits);
function bytes(value: number): string {
  if (value >= 2 ** 30) return `${(value / 2 ** 30).toFixed(1)} GiB`;
  if (value >= 2 ** 20) return `${(value / 2 ** 20).toFixed(1)} MiB`;
  if (value >= 2 ** 10) return `${(value / 2 ** 10).toFixed(1)} KiB`;
  return `${value} B`;
}

// ── W^O mixes the heads ───────────────────────────────────────────────────────

export function MixingFigure({
  caption,
  concatenated,
  wo,
  output,
  terms,
  dV,
  note,
}: {
  caption: string;
  concatenated: TensorData;
  wo: TensorData;
  output: TensorData;
  terms: readonly (readonly (readonly number[])[])[];
  dV: number;
  note?: string;
}) {
  const [row, setRow] = useState(0);
  const [column, setColumn] = useState(0);
  const features = concatenated.values[0]?.length ?? 0;
  const outputs = output.values[0]?.length ?? 0;
  const height = 40 + Math.max(features, outputs) * 30;
  const y = (i: number) => 32 + i * 30;
  const cellTerms = terms[row]?.[column] ?? [];
  const weightColumn = wo.values.map((r) => r[column] ?? 0);

  return (
    <MhFigure caption={caption} {...optional(note)}>
      <div className="flex flex-col gap-2">
        <ToggleGroup label="Token" options={concatenated.rowLabels.map((label, i) => ({ label, value: i }))} value={row} onChange={setRow} />
        <ToggleGroup label="Output feature" options={output.columnLabels.map((label, j) => ({ label, value: j }))} value={column} onChange={setColumn} />
      </div>
      <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,22rem)_1fr]">
        <svg
          viewBox={`0 0 360 ${height}`}
          className="w-full max-w-sm"
          role="img"
          aria-label={`Output feature ${output.columnLabels[column]} of ${concatenated.rowLabels[row]} reads ${weightColumn.filter((w) => w !== 0).length} of the ${features} concatenated features: green lines add, red dashed lines subtract.`}
        >
          <text x="10" y="16" className="fill-muted text-[11px]">
            concatenated features
          </text>
          <text x="350" y="16" textAnchor="end" className="fill-muted text-[11px]">
            output
          </text>
          {weightColumn.map((w, r) =>
            w === 0 ? null : (
              <line
                key={r}
                x1={120}
                y1={y(r)}
                x2={262}
                y2={y(column)}
                stroke={w > 0 ? "#34d399" : "#f87171"}
                strokeWidth={1 + 2.5 * Math.min(Math.abs(w), 2)}
                strokeDasharray={w > 0 ? undefined : "5 3"}
                className="motion-safe:transition-all motion-safe:duration-500"
              />
            ),
          )}
          {Array.from({ length: features }, (_, r) => {
            const head = Math.floor(r / dV);
            return (
              <g key={`f${r}`}>
                <rect x={10} y={y(r) - 11} width={110} height={22} rx={6} fill="#0b1120" stroke={headStyle(head).hex} />
                <text x={18} y={y(r) + 4} className="font-mono text-[11px]" fill={headStyle(head).hex}>
                  {concatenated.columnLabels[r]}
                </text>
                <text x={112} y={y(r) + 4} textAnchor="end" className="fill-fg font-mono text-[11px]">
                  {formatCell(concatenated.values[row]?.[r] ?? 0, 2)}
                </text>
              </g>
            );
          })}
          {Array.from({ length: outputs }, (_, j) => (
            <g key={`o${j}`}>
              <rect x={262} y={y(j) - 11} width={88} height={22} rx={6} fill={j === column ? "#3b82f6" : "#0b1120"} stroke="#263449" />
              <text x={270} y={y(j) + 4} className="fill-fg font-mono text-[11px]">
                {output.columnLabels[j]}
              </text>
              <text x={344} y={y(j) + 4} textAnchor="end" className="fill-fg font-mono text-[11px]">
                {formatCell(output.values[row]?.[j] ?? 0, 2)}
              </text>
            </g>
          ))}
        </svg>
        <div className="flex flex-col gap-2 text-sm text-muted">
          <p>
            <MathText text={`Output[${concatenated.rowLabels[row]}, ${output.columnLabels[column]}] = Σ concat · W^O column ${output.columnLabels[column]}:`} />
          </p>
          <ul className="flex flex-col gap-0.5 font-mono text-xs">
            {cellTerms.map((t, r) =>
              weightColumn[r] === 0 ? null : (
                <li key={r} style={{ color: headStyle(Math.floor(r / dV)).hex }}>
                  {formatCell(concatenated.values[row]?.[r] ?? 0, 2)} × ({number(weightColumn[r] ?? 0)}) = {formatCell(t, 2)} <span className="text-muted">from {headStyle(Math.floor(r / dV)).name}</span>
                </li>
              ),
            )}
          </ul>
          <p className="font-mono text-xs text-fg">
            total = {formatCell(output.values[row]?.[column] ?? 0, 2)} <span className="text-muted">({weightColumn.filter((w) => w === 0).length} terms are × 0 and not drawn)</span>
          </p>
          <p className="text-xs">Green, solid: a positive W<sup>O</sup> entry (adds). Red, dashed: a negative entry (subtracts). Line width shows the size of the entry.</p>
        </div>
      </div>
    </MhFigure>
  );
}

// ── Before and after W^O: contributions by head ───────────────────────────────

export function MixingCompareFigure({
  caption,
  tokens,
  concatenated,
  output,
  contributions,
  dV,
  note,
}: {
  caption: string;
  tokens: readonly string[];
  concatenated: TensorData;
  output: TensorData;
  contributions: readonly (readonly (readonly number[])[])[];
  dV: number;
  note?: string;
}) {
  const [token, setToken] = useState(0);
  const [stage, setStage] = useState<"before" | "after">("before");
  const after = stage === "after";
  // Each row: the parts by head (before W^O a feature has exactly one part, from its own head).
  const rows = after
    ? (output.values[token] ?? []).map((value, j) => ({ label: output.columnLabels[j] ?? "", value, parts: contributions[token]?.[j] ?? [] }))
    : (concatenated.values[token] ?? []).map((value, r) => {
        const head = Math.floor(r / dV);
        return { label: concatenated.columnLabels[r] ?? "", value, parts: Array.from({ length: Math.ceil((concatenated.values[0]?.length ?? 0) / dV) }, (_, h) => (h === head ? value : 0)) };
      });
  const extent = Math.max(
    1e-9,
    ...rows.flatMap((r) => [r.parts.filter((p) => p > 0).reduce((s, p) => s + p, 0), -r.parts.filter((p) => p < 0).reduce((s, p) => s + p, 0)]),
  );
  const pct = (v: number) => `${(Math.abs(v) / extent) * 50}%`;

  return (
    <MhFigure caption={caption} {...optional(note)}>
      <div className="flex flex-wrap gap-4">
        <ToggleGroup label="Token" options={tokens.map((t, i) => ({ label: t, value: i }))} value={token} onChange={setToken} />
        <ToggleGroup<"before" | "after">
          label="Show"
          options={[
            { label: "before W^O (Concat)", value: "before" },
            { label: "after W^O", value: "after" },
          ]}
          value={stage}
          onChange={setStage}
        />
      </div>
      <ul className="flex flex-col gap-1.5" aria-label={`${after ? "Output" : "Concatenated"} features of ${tokens[token]}, split by the head they come from`}>
        {rows.map((r) => {
          let positive = 0;
          let negative = 0;
          return (
            <li key={r.label} className="grid grid-cols-[2rem_1fr_3.5rem] items-center gap-2 font-mono text-xs">
              <span className="text-muted">{r.label}</span>
              <span className="relative h-4 rounded bg-canvas" aria-label={r.parts.map((p, h) => `${headStyle(h).name} ${formatCell(p, 3)}`).join(", ")} role="img">
                <span aria-hidden="true" className="absolute top-0 left-1/2 h-4 border-l border-line" />
                {r.parts.map((p, h) => {
                  if (p === 0) return null;
                  const start = p > 0 ? positive : negative;
                  if (p > 0) positive += p;
                  else negative += p;
                  return (
                    <span
                      key={h}
                      aria-hidden="true"
                      className="absolute top-0.5 h-3 rounded-sm motion-safe:transition-all motion-safe:duration-500"
                      style={{
                        backgroundColor: headStyle(h).hex,
                        width: pct(p),
                        left: p > 0 ? `calc(50% + ${pct(start)})` : undefined,
                        right: p < 0 ? `calc(50% + ${pct(start)})` : undefined,
                      }}
                    />
                  );
                })}
              </span>
              <span className="text-right text-fg">{formatCell(r.value, 3)}</span>
            </li>
          );
        })}
      </ul>
      <p className="text-xs leading-5 text-muted" aria-live="polite">
        {after ? (
          <>
            After W<sup>O</sup>, every output feature has a part from <HeadName head={0} /> and a part from <HeadName head={1} /> (bars right of the centre add, left subtract): the
            heads are combined, and the width is back to <MathText text="d_model" /> for the residual connection.
          </>
        ) : (
          <>
            Before W<sup>O</sup>, each feature comes from exactly one head: a0–a3 only from <HeadName head={0} />, b0–b3 only from <HeadName head={1} />. Nothing has been combined
            yet.
          </>
        )}
      </p>
    </MhFigure>
  );
}

// ── RoPE: a query and a key, and a common shift ───────────────────────────────

const RADIUS = 46;

function Arrow({ x, y, colour, dashed = false, faint = false }: { x: number; y: number; colour: string; dashed?: boolean; faint?: boolean }) {
  const length = Math.hypot(x, y);
  if (length === 0) return null;
  const ux = x / length;
  const uy = y / length;
  const head = 6;
  // SVG y grows downward, so the vector (x, y) is drawn at (x, −y).
  const tip = [x, -y] as const;
  const left = [x - head * ux - head * 0.5 * uy, -(y - head * uy + head * 0.5 * ux)] as const;
  const right = [x - head * ux + head * 0.5 * uy, -(y - head * uy - head * 0.5 * ux)] as const;
  return (
    <g opacity={faint ? 0.35 : 1} className="motion-safe:transition-all motion-safe:duration-500">
      <line x1={0} y1={0} x2={tip[0]} y2={tip[1]} stroke={colour} strokeWidth={faint ? 1.5 : 2.5} strokeDasharray={dashed ? "3 3" : undefined} />
      {!faint && <polygon points={`${tip[0]},${tip[1]} ${left[0]},${left[1]} ${right[0]},${right[1]}`} fill={colour} />}
    </g>
  );
}

export function RopeFigure({
  caption,
  heads,
  positions,
  angles,
  queryToken,
  keyToken,
  note,
}: {
  caption: string;
  heads: readonly RopeHeadData[];
  positions: number;
  angles: readonly (readonly number[])[];
  queryToken: string;
  keyToken: string;
  note?: string;
}) {
  const [head, setHead] = useState(0);
  const [m0, setM0] = useState(0);
  const [n0, setN0] = useState(2);
  const player = usePlayer(positions - Math.max(m0, n0), 1100);
  const shift = player.step;
  const m = m0 + shift;
  const n = n0 + shift;
  const data = heads[head];
  if (!data) return null;
  const pairs = data.query.length / 2;
  const q = data.rotatedQueries[m] ?? [];
  const k = data.rotatedKeys[n] ?? [];
  const score = data.scores[m]?.[n] ?? 0;
  const startScore = data.scores[m0]?.[n0] ?? 0;
  const scale = (p: number) => RADIUS / Math.max(1e-9, Math.hypot(data.query[2 * p] ?? 0, data.query[2 * p + 1] ?? 0), Math.hypot(data.key[2 * p] ?? 0, data.key[2 * p + 1] ?? 0));
  const positionOptions = Array.from({ length: positions }, (_, i) => ({ label: String(i), value: i }));

  return (
    <MhFigure caption={caption} {...optional(note)}>
      <div className="flex flex-col gap-2">
        <ToggleGroup
          label="Head"
          options={heads.map((_, h) => ({ label: headStyle(h).name, value: h, swatch: headStyle(h).hex }))}
          value={head}
          onChange={(v) => {
            setHead(v);
            player.reset();
          }}
        />
        <ToggleGroup
          label={`Query ${queryToken} at position m`}
          options={positionOptions}
          value={m0}
          onChange={(v) => {
            setM0(v);
            player.reset();
          }}
        />
        <ToggleGroup
          label={`Key ${keyToken} at position n`}
          options={positionOptions}
          value={n0}
          onChange={(v) => {
            setN0(v);
            player.reset();
          }}
        />
      </div>
      <PlayerControls player={player} label="Shift both positions" stepLabel={`shift +${shift}: query at ${m}, key at ${n}, offset n − m = ${n - m}`} />
      <div className="flex flex-wrap gap-4">
        {Array.from({ length: pairs }, (_, p) => {
          const s = scale(p);
          const delta = data.pairAngles[m]?.[n]?.[p] ?? 0;
          return (
            <figure key={p} className="flex flex-col items-center gap-1">
              <svg
                viewBox="-62 -62 124 124"
                className="size-40"
                role="img"
                aria-label={`Pair ${p + 1}: query at position ${m} and key at position ${n}; angle from query to key ${formatCell(delta, 2)} radians. Faint dashed arrows are the unrotated vectors.`}
              >
                <circle r={RADIUS} fill="none" stroke="#263449" />
                <line x1={-58} x2={58} stroke="#263449" />
                <line y1={-58} y2={58} stroke="#263449" />
                <Arrow x={(data.query[2 * p] ?? 0) * s} y={(data.query[2 * p + 1] ?? 0) * s} colour="#38bdf8" dashed faint />
                <Arrow x={(data.key[2 * p] ?? 0) * s} y={(data.key[2 * p + 1] ?? 0) * s} colour="#34d399" dashed faint />
                <Arrow x={(q[2 * p] ?? 0) * s} y={(q[2 * p + 1] ?? 0) * s} colour="#38bdf8" />
                <Arrow x={(k[2 * p] ?? 0) * s} y={(k[2 * p + 1] ?? 0) * s} colour="#34d399" />
              </svg>
              <figcaption className="text-center font-mono text-[11px] leading-4 text-muted">
                pair {p + 1}: turns {formatCell(angles[1]?.[p] ?? 0, 2)} rad per position
                <br />
                angle q→k: <span className="text-fg">{formatCell(delta, 2)} rad</span>
              </figcaption>
            </figure>
          );
        })}
        <div className="flex min-w-[14rem] flex-1 flex-col gap-2 text-xs text-muted">
          <p>
            <span className="text-sky-300">Query</span> <MathText text={data.queryName} /> at m = {m}; <span className="text-emerald-300">key</span>{" "}
            <MathText text={data.keyName} /> at n = {n}.
          </p>
          <p className="font-mono text-sm text-fg">
            q<sub>m</sub>·k<sub>n</sub> = {formatCell(score, 4)}
          </p>
          <p>
            Before rotation: q·k = {formatCell(data.unrotatedScore, 4)}. At the starting positions ({m0}, {n0}): {formatCell(startScore, 4)}.
          </p>
          <p className={Math.abs(score - startScore) < 1e-9 ? "text-emerald-300" : "text-red-300"} aria-live="polite">
            {shift === 0 ? "Press Step or Play to shift both positions by the same amount." : Math.abs(score - startScore) < 1e-9 ? `Shifted by ${shift}: the dot product is unchanged, because the offset n − m is still ${n - m}.` : "The dot product changed."}
          </p>
        </div>
      </div>
      <ScoreGrid scores={data.scores} m={m} n={n} />
    </MhFigure>
  );
}

/** Every q_m·k_n as a grid: equal values run along each diagonal, because the score depends only on n − m. */
function ScoreGrid({ scores, m, n }: { scores: readonly (readonly number[])[]; m: number; n: number }) {
  const extent = Math.max(1e-9, ...scores.flat().map(Math.abs));
  return (
    <div className="flex flex-col gap-1">
      <p className="text-xs text-muted">
        All scores q<sub>m</sub>·k<sub>n</sub> (rows m = query position, columns n = key position). The highlighted diagonal has the current offset n − m = {n - m}; every cell on it
        is equal.
      </p>
      <Scroll label="Scores for every query and key position">
        <table className="border-collapse font-mono text-[10px]">
          <caption className="sr-only">Rotated dot products by query position (rows) and key position (columns)</caption>
          <thead>
            <tr>
              <td className="px-1 text-muted">m↓ n→</td>
              {scores[0]?.map((_, j) => (
                <th key={j} scope="col" className="w-10 font-normal text-muted">
                  {j}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {scores.map((row, i) => (
              <tr key={i}>
                <th scope="row" className="px-1 font-normal text-muted">
                  {i}
                </th>
                {row.map((v, j) => {
                  const onDiagonal = j - i === n - m;
                  const current = i === m && j === n;
                  return (
                    <td
                      key={j}
                      className={`h-7 w-10 text-center tabular-nums ${current ? "font-semibold text-fg outline-2 -outline-offset-2 outline-fg" : onDiagonal ? "text-fg" : "text-muted"}`}
                      style={{ backgroundColor: onDiagonal ? `rgba(59,130,246,${(0.15 + 0.5 * Math.abs(v) / extent).toFixed(3)})` : `rgba(148,163,184,${(0.05 + 0.2 * Math.abs(v) / extent).toFixed(3)})` }}
                    >
                      {formatCell(v, 2)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </Scroll>
    </div>
  );
}

// ── Parameters versus heads ───────────────────────────────────────────────────

export function ParametersFigure({
  caption,
  dModel,
  sequenceLength,
  rows,
  note,
}: {
  caption: string;
  dModel: number;
  sequenceLength: number;
  rows: readonly { heads: number; dK: number; parameters: number; multiplications: number; attentionEntries: number }[];
  note?: string;
}) {
  const max = {
    parameters: Math.max(...rows.map((r) => r.parameters)),
    multiplications: Math.max(...rows.map((r) => r.multiplications)),
    attentionEntries: Math.max(...rows.map((r) => r.attentionEntries)),
  };
  const columns = [
    { key: "parameters" as const, label: "learned parameters", color: "#60a5fa" },
    { key: "multiplications" as const, label: `multiplications (n = ${big(sequenceLength)})`, color: "#2dd4bf" },
    { key: "attentionEntries" as const, label: `attention weights stored (n = ${big(sequenceLength)})`, color: "#fbbf24" },
  ];
  return (
    <MhFigure caption={caption} {...optional(note)}>
      <Scroll label={`Counts for d_model = ${dModel}`}>
        <table className="w-full min-w-[36rem] border-collapse text-xs">
          <caption className="sr-only">Counts per number of heads at d_model = {dModel}</caption>
          <thead>
            <tr className="text-[11px] text-muted">
              <th scope="col" className="py-1 text-left font-normal">
                h (<MathText text="d_k" />)
              </th>
              {columns.map((c) => (
                <th key={c.key} scope="col" className="py-1 text-left font-normal">
                  {c.label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.heads} className="border-t border-line">
                <th scope="row" className="py-1.5 text-left font-mono font-normal text-fg">
                  {r.heads} ({r.dK})
                </th>
                {columns.map((c) => (
                  <td key={c.key} className="py-1.5 pr-3">
                    <div className="flex items-center gap-2">
                      <span className="h-2.5 w-24 rounded-full bg-canvas" aria-hidden="true">
                        <span className="block h-2.5 rounded-full" style={{ width: `${(r[c.key] / max[c.key]) * 100}%`, backgroundColor: c.color }} />
                      </span>
                      <span className="font-mono text-fg">{big(r[c.key])}</span>
                    </div>
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </Scroll>
    </MhFigure>
  );
}

// ── Cost versus sequence length ───────────────────────────────────────────────

export function CostFigure({
  caption,
  dModel,
  heads,
  rows,
  bytesPerNumber,
  note,
}: {
  caption: string;
  dModel: number;
  heads: number;
  rows: readonly { sequenceLength: number; projection: number; attention: number; output: number; total: number; attentionEntries: number; attentionBytes: number }[];
  bytesPerNumber: number;
  note?: string;
}) {
  const [index, setIndex] = useState(0);
  const row = rows[index] ?? rows[0];
  if (!row) return null;
  const parts = [
    { label: "Q, K, V projections (∝ n)", value: row.projection, color: "#60a5fa" },
    { label: "scores and A·V (∝ n²)", value: row.attention, color: "#fbbf24" },
    { label: "output projection W^O (∝ n)", value: row.output, color: "#a78bfa" },
  ];
  // Growth chart: the n² share of the multiplications at every length (x spaced evenly; each step multiplies n by 4).
  const W = 320;
  const H = 120;
  const px = (i: number) => 30 + (i * (W - 50)) / Math.max(1, rows.length - 1);
  const py = (share: number) => 10 + (1 - share) * (H - 34);
  const share = (r: (typeof rows)[number]) => r.attention / r.total;
  const linear = (r: (typeof rows)[number]) => (r.projection + r.output) / r.total;

  return (
    <MhFigure caption={caption} {...optional(note)}>
      <ToggleGroup label="Sequence length n" options={rows.map((r, i) => ({ label: big(r.sequenceLength), value: i }))} value={index} onChange={setIndex} />
      <div className="flex flex-col gap-2" aria-live="polite">
        <div className="flex h-6 w-full overflow-hidden rounded-lg" role="img" aria-label={parts.map((p) => `${p.label}: ${Math.round((p.value / row.total) * 100)}%`).join("; ")}>
          {parts.map((p) => (
            <span key={p.label} className="h-6 motion-safe:transition-all motion-safe:duration-500" style={{ width: `${(p.value / row.total) * 100}%`, backgroundColor: p.color }} />
          ))}
        </div>
        <ul className="grid gap-1 text-xs text-muted sm:grid-cols-3">
          {parts.map((p) => (
            <li key={p.label} className="flex items-center gap-2">
              <span aria-hidden="true" className="size-2.5 shrink-0 rounded-sm" style={{ backgroundColor: p.color }} />
              <MathText text={p.label} />: <span className="font-mono text-fg">{Math.round((p.value / row.total) * 100)}%</span>
            </li>
          ))}
        </ul>
        <p className="text-sm text-muted">
          <MathText text={`d_model = ${dModel}, h = ${heads}, n = ${big(row.sequenceLength)}`} />: <span className="font-mono text-fg">{big(row.total)}</span> multiplications; {heads}{" "}
          attention matrices of n × n = <span className="font-mono text-fg">{big(row.attentionEntries)}</span> weights, about <span className="font-mono text-fg">{bytes(row.attentionBytes)}</span>{" "}
          at {bytesPerNumber} bytes each, per sequence and per layer, if they are all stored at once.
        </p>
      </div>
      <figure className="flex flex-col gap-1">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full max-w-md" role="img" aria-label={`Share of multiplications as n grows: ${rows.map((r) => `n = ${big(r.sequenceLength)}: ${Math.round(share(r) * 100)}% in the n² terms`).join("; ")}`}>
          {[0, 0.5, 1].map((t) => (
            <g key={t}>
              <line x1={30} x2={W - 20} y1={py(t)} y2={py(t)} stroke="#263449" />
              <text x={26} y={py(t) + 3} textAnchor="end" className="fill-muted text-[9px]">
                {t * 100}%
              </text>
            </g>
          ))}
          <polyline points={rows.map((r, i) => `${px(i)},${py(share(r))}`).join(" ")} fill="none" stroke="#fbbf24" strokeWidth={2} />
          <polyline points={rows.map((r, i) => `${px(i)},${py(linear(r))}`).join(" ")} fill="none" stroke="#60a5fa" strokeWidth={2} strokeDasharray="4 3" />
          {rows.map((r, i) => (
            <g key={r.sequenceLength}>
              <circle cx={px(i)} cy={py(share(r))} r={i === index ? 4.5 : 2.5} fill="#fbbf24" />
              <text x={px(i)} y={H - 6} textAnchor="middle" className={`text-[9px] ${i === index ? "fill-fg" : "fill-muted"}`}>
                {big(r.sequenceLength)}
              </text>
            </g>
          ))}
        </svg>
        <figcaption className="text-xs text-muted">
          <span className="text-amber-300">Solid:</span> share in the n² terms (scores and A·V). <span className="text-blue-400">Dashed:</span> share in the projections and W<sup>O</sup>{" "}
          (∝ n). Each step multiplies n by 4.
        </figcaption>
      </figure>
    </MhFigure>
  );
}
