"use client";

import { Fragment, useState, type ReactNode } from "react";
import { formatCell, percent } from "@/components/attention/format";
import { GroupedTensor, MathText, MhFigure, PlayerControls, Scroll, ToggleGroup, usePlayer } from "@/components/multi-head/ui";
import type { DiagramNode, DistributionVariant, FigureVector, LlmFigure, Tone } from "@/content/llm/figure-types";

/**
 * The figures of Modules 06–08. They draw data computed in content/<module>/lesson-figures.ts and
 * compute nothing themselves beyond layout. Built on the Module 05 figure kit (MhFigure, player,
 * toggles, tensors, MathText), so notation, motion and accessibility behave the same everywhere.
 */

export const TONES: Record<Tone, { hex: string; text: string; border: string }> = {
  input: { hex: "#cbd5e1", text: "text-slate-300", border: "border-slate-400" },
  attention: { hex: "#38bdf8", text: "text-sky-300", border: "border-sky-400" },
  ffn: { hex: "#a78bfa", text: "text-violet-300", border: "border-violet-400" },
  norm: { hex: "#2dd4bf", text: "text-teal-300", border: "border-teal-400" },
  residual: { hex: "#fbbf24", text: "text-amber-300", border: "border-amber-400" },
  output: { hex: "#34d399", text: "text-emerald-300", border: "border-emerald-400" },
  logits: { hex: "#fb7185", text: "text-rose-300", border: "border-rose-400" },
  cache: { hex: "#fb923c", text: "text-orange-300", border: "border-orange-400" },
  muted: { hex: "#64748b", text: "text-slate-400", border: "border-slate-500" },
};

const num = (v: number, digits = 2) => formatCell(v, Number.isInteger(v) ? 0 : digits);
const optional = (note?: string) => (note ? { note } : {});

// ── Signed bars ─────────────────────────────────────────────────────────────────

/** One vector as vertical signed bars around a zero line; every value written above or below its bar. */
function SignedBars({ vector, features, top }: { vector: FigureVector; features: readonly string[]; top: number }) {
  const width = 26 * vector.values.length + 12;
  const mid = 52;
  const scale = 40 / Math.max(top, 1e-9);
  const hex = TONES[vector.tone].hex;
  return (
    <figure className="flex shrink-0 flex-col items-center gap-1">
      <svg viewBox={`0 0 ${width} 118`} style={{ width: width * 1.15, maxWidth: "100%" }} role="img" aria-label={`${vector.name}: ${vector.values.map((v, i) => `${features[i] ?? i} ${num(v)}`).join(", ")}`}>
        <line x1={4} x2={width - 4} y1={mid} y2={mid} stroke="#475569" />
        {vector.values.map((v, i) => {
          const x = 8 + i * 26;
          const h = Math.abs(v) * scale;
          return (
            <g key={i}>
              <rect x={x} y={v >= 0 ? mid - h : mid} width={18} height={Math.max(h, 0.5)} rx={2} fill={hex} fillOpacity={v >= 0 ? 0.85 : 0.45} className="motion-safe:transition-all motion-safe:duration-500" />
              <text x={x + 9} y={v >= 0 ? mid - h - 3 : mid + h + 10} textAnchor="middle" className="fill-fg font-mono text-[9px]">
                {num(v)}
              </text>
              <text x={x + 9} y={113} textAnchor="middle" className="fill-muted font-mono text-[9px]">
                {features[i] ?? i}
              </text>
            </g>
          );
        })}
      </svg>
      <figcaption className={`text-center font-mono text-xs ${TONES[vector.tone].text}`}>
        <MathText text={vector.name} />
        {vector.note && (
          <span className="block font-sans text-[11px] text-muted">
            <MathText text={vector.note} />
          </span>
        )}
      </figcaption>
    </figure>
  );
}

export function VectorRow({ vectors, features, operators }: { vectors: readonly FigureVector[]; features: readonly string[]; operators?: readonly string[] }) {
  const top = Math.max(...vectors.flatMap((v) => v.values.map(Math.abs)));
  return (
    <Scroll label="Vectors">
      <div className="flex w-max items-center gap-2 py-1">
        {vectors.map((vector, i) => (
          <Fragment key={`${vector.name}-${i}`}>
            {i > 0 && operators?.[i - 1] && <span className="px-1 font-mono text-lg text-muted">{operators[i - 1]}</span>}
            <SignedBars vector={vector} features={features} top={top} />
          </Fragment>
        ))}
      </div>
    </Scroll>
  );
}

// ── Kinds ───────────────────────────────────────────────────────────────────────

function StagesFigure({ figure }: { figure: Extract<LlmFigure, { kind: "stages" }> }) {
  const player = usePlayer(figure.stages.length, 1600);
  const stage = figure.stages[player.step] ?? figure.stages[0];
  if (!stage) return null;
  return (
    <MhFigure caption={figure.caption} {...optional(figure.note)}>
      <PlayerControls player={player} label={figure.caption} stepLabel={stage.label} />
      <ol className="flex flex-wrap gap-1.5" aria-label="Stages">
        {figure.stages.map((s, i) => (
          <li key={s.label}>
            <button
              type="button"
              aria-pressed={i === player.step}
              onClick={() => player.goTo(i)}
              className={`rounded-lg border px-2.5 py-1 text-xs focus-visible:outline-2 focus-visible:outline-accent ${i === player.step ? "border-accent bg-accent/20 text-fg" : i < player.step ? "border-line text-fg/80" : "border-line text-muted"}`}
            >
              <span className="mr-1 font-mono text-[10px] text-muted">{i + 1}</span>
              <MathText text={s.label} />
            </button>
          </li>
        ))}
      </ol>
      <p className="text-sm leading-6 text-muted">
        <MathText text={stage.note} />
      </p>
      {stage.tensors.length > 0 && (
        <Scroll label="Tensors at this stage">
          <div className="flex w-max items-start gap-4 py-1">
            {stage.tensors.map((t, i) => (
              <GroupedTensor
                key={`${t.tensor.name}-${i}`}
                tensor={t.tensor}
                nameClass={TONES[t.tone ?? "input"].text}
                {...(t.highlightRow !== undefined ? { highlightRow: t.highlightRow } : {})}
                {...(t.highlightColumn !== undefined ? { highlightColumn: t.highlightColumn } : {})}
              />
            ))}
          </div>
        </Scroll>
      )}
      {stage.vectors && stage.vectors.length > 0 && <VectorRow vectors={stage.vectors} features={(stage.vectors[0]?.values ?? []).map((_, i) => `d${i}`)} />}
    </MhFigure>
  );
}

function VectorsFigure({ figure }: { figure: Extract<LlmFigure, { kind: "vectors" }> }) {
  const [index, setIndex] = useState(0);
  const variant = figure.variants[index] ?? figure.variants[0];
  if (!variant) return null;
  return (
    <MhFigure caption={figure.caption} {...optional(figure.note)}>
      {figure.variants.length > 1 && <ToggleGroup label="Show" options={figure.variants.map((v, i) => ({ label: v.label, value: i }))} value={index} onChange={setIndex} />}
      <VectorRow vectors={variant.vectors} features={figure.features} />
      <p className="text-sm leading-6 text-muted" aria-live="polite">
        <MathText text={variant.note} />
      </p>
    </MhFigure>
  );
}

function CurvesFigure({ figure }: { figure: Extract<LlmFigure, { kind: "curves" }> }) {
  const [probe, setProbe] = useState(Math.floor(figure.probes.length / 2));
  const xs = figure.xs;
  const all = figure.curves.flatMap((c) => c.ys);
  const [x0, x1] = [xs[0] ?? 0, xs[xs.length - 1] ?? 1];
  const [y0, y1] = [Math.min(0, ...all), Math.max(...all)];
  const W = 360;
  const H = 220;
  const px = (x: number) => 30 + ((x - x0) / (x1 - x0 || 1)) * (W - 40);
  const py = (y: number) => H - 22 - ((y - y0) / (y1 - y0 || 1)) * (H - 36);
  const current = figure.probes[probe];
  return (
    <MhFigure caption={figure.caption} {...optional(figure.note)}>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full self-center" style={{ maxWidth: W * 1.4 }} role="img" aria-label={`${figure.caption}. ${current ? `At x = ${num(current.x)}: ${figure.curves.map((c, i) => `${c.label} ${num(current.values[i] ?? 0, 3)}`).join(", ")}` : ""}`}>
        <line x1={px(x0)} x2={px(x1)} y1={py(0)} y2={py(0)} stroke="#475569" />
        <line x1={px(0)} x2={px(0)} y1={py(y0)} y2={py(y1)} stroke="#475569" />
        <text x={px(x1)} y={py(0) + 14} textAnchor="end" className="fill-muted font-mono text-[10px]">
          x = {num(x1)}
        </text>
        <text x={px(x0)} y={py(0) + 14} className="fill-muted font-mono text-[10px]">
          {num(x0)}
        </text>
        <text x={px(0) + 4} y={py(y1) + 8} className="fill-muted font-mono text-[10px]">
          {num(y1)}
        </text>
        {figure.curves.map((curve) => (
          <polyline
            key={curve.label}
            points={xs.map((x, i) => `${px(x).toFixed(1)},${py(curve.ys[i] ?? 0).toFixed(1)}`).join(" ")}
            fill="none"
            stroke={TONES[curve.tone].hex}
            strokeWidth={2}
            strokeDasharray={curve.dashed ? "5 4" : undefined}
          />
        ))}
        {current && (
          <g>
            <line x1={px(current.x)} x2={px(current.x)} y1={py(y0)} y2={py(y1)} stroke="#94a3b8" strokeDasharray="2 3" />
            {figure.curves.map((curve, i) => (
              <circle key={curve.label} cx={px(current.x)} cy={py(current.values[i] ?? 0)} r={4} fill={TONES[curve.tone].hex} className="motion-safe:transition-all motion-safe:duration-300" />
            ))}
          </g>
        )}
      </svg>
      <label className="flex flex-wrap items-center gap-3 text-sm text-muted">
        <span>x</span>
        <input type="range" min={0} max={figure.probes.length - 1} value={probe} onChange={(e) => setProbe(Number(e.target.value))} className="w-56 accent-blue-500" aria-valuetext={current ? `x = ${num(current.x)}` : ""} />
        <span className="font-mono text-fg">{current ? num(current.x) : ""}</span>
      </label>
      <ul className="flex flex-wrap gap-x-5 gap-y-1 text-xs" aria-live="polite">
        {figure.curves.map((curve, i) => (
          <li key={curve.label} className="flex items-center gap-1.5">
            <span aria-hidden="true" className="h-0.5 w-4" style={{ backgroundColor: TONES[curve.tone].hex }} />
            <span className={TONES[curve.tone].text}>
              <MathText text={curve.label} />
            </span>
            <span className="font-mono text-fg">{current ? num(current.values[i] ?? 0, 4) : ""}</span>
          </li>
        ))}
      </ul>
    </MhFigure>
  );
}

function DiagramNodes({ nodes }: { nodes: readonly DiagramNode[] }): ReactNode {
  return (
    <ol className="flex flex-col items-stretch gap-1">
      {nodes.map((node, i) => (
        <li key={i} className="flex flex-col items-stretch gap-1">
          {i > 0 && (
            <span aria-hidden="true" className="self-center text-xs leading-none text-muted">
              ↓
            </span>
          )}
          <DiagramNodeView node={node} />
        </li>
      ))}
    </ol>
  );
}

function DiagramNodeView({ node }: { node: DiagramNode }) {
  switch (node.kind) {
    case "io":
      return (
        <span className="rounded-md bg-canvas px-2 py-1 text-center text-xs text-fg">
          <MathText text={node.label} />
          {node.shape && <span className="ml-1.5 whitespace-nowrap font-mono text-[10px] text-muted">{node.shape}</span>}
        </span>
      );
    case "op":
      return (
        <span className={`rounded-lg border px-2.5 py-1.5 text-center text-xs ${TONES[node.tone].border} ${TONES[node.tone].text} bg-canvas/60`}>
          <MathText text={node.label} />
          {node.detail && (
            <span className="block text-[10px] text-muted">
              <MathText text={node.detail} />
            </span>
          )}
        </span>
      );
    case "input":
      return (
        <span className={`self-start rounded-full border border-dashed px-2 py-0.5 text-[11px] ${TONES[node.tone].border} ${TONES[node.tone].text}`}>
          ⇢ <MathText text={node.label} />
        </span>
      );
    case "sublayer":
      return (
        <div className="flex flex-col gap-1">
          <div className="flex items-stretch gap-2">
            {node.residual && (
              <div className="relative w-4 shrink-0" aria-hidden="true">
                <span className="absolute top-1 bottom-0 left-1.5 border-l-2 border-dashed border-amber-400/80" />
              </div>
            )}
            <div className="flex min-w-0 flex-1 flex-col gap-1 rounded-xl border border-line p-2">
              {node.label && <span className="text-[10px] tracking-wide text-muted uppercase">{node.label}</span>}
              <DiagramNodes nodes={node.nodes} />
            </div>
          </div>
          {node.residual && (
            <span className="self-center rounded-full border border-amber-400 px-2 text-xs text-amber-300" title="residual addition">
              ⊕ <span className="text-[10px] text-muted">add the sub-layer&rsquo;s input (residual)</span>
            </span>
          )}
        </div>
      );
  }
}

function DiagramFigure({ figure }: { figure: Extract<LlmFigure, { kind: "diagram" }> }) {
  const [index, setIndex] = useState(0);
  const variant = figure.variants[index] ?? figure.variants[0];
  if (!variant) return null;
  return (
    <MhFigure caption={figure.caption} {...optional(figure.note)}>
      {figure.variants.length > 1 && <ToggleGroup label="Architecture" options={figure.variants.map((v, i) => ({ label: v.label, value: i }))} value={index} onChange={setIndex} />}
      <div className="grid gap-3" style={{ gridTemplateColumns: `repeat(auto-fit, minmax(13rem, 1fr))` }}>
        {variant.columns.map((column) => (
          <section key={column.title} aria-label={column.title} className="flex min-w-0 flex-col gap-2 rounded-xl bg-canvas/40 p-3">
            <p className="flex items-baseline justify-between text-sm font-medium text-fg">
              <MathText text={column.title} />
              {column.repeat && <span className="font-mono text-xs text-amber-300">{column.repeat}</span>}
            </p>
            <DiagramNodes nodes={column.nodes} />
          </section>
        ))}
      </div>
      <p className="text-sm leading-6 text-muted" aria-live="polite">
        <MathText text={variant.note} />
      </p>
    </MhFigure>
  );
}

function MasksFigure({ figure }: { figure: Extract<LlmFigure, { kind: "masks" }> }) {
  return (
    <MhFigure caption={figure.caption} {...optional(figure.note)}>
      <div className="flex flex-wrap gap-5">
        {figure.grids.map((grid) => (
          <div key={grid.label} className="flex min-w-0 flex-col gap-1.5">
            <p className={`text-sm font-medium ${TONES[grid.tone].text}`}>
              <MathText text={grid.label} />
            </p>
            <Scroll label={grid.label}>
              <table className="border-collapse font-mono text-[11px]">
                <caption className="sr-only">{grid.label}: rows are queries, columns are keys; ✓ may attend</caption>
                <thead>
                  <tr>
                    <td />
                    {grid.columns.map((c) => (
                      <th key={c} scope="col" className="px-1 font-normal text-muted">
                        {c}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {grid.allowed.map((row, i) => (
                    <tr key={i}>
                      <th scope="row" className="pr-1.5 text-left font-normal text-muted">
                        {grid.rows[i]}
                      </th>
                      {row.map((ok, j) => (
                        <td key={j} className="p-0.5">
                          <span className="flex size-6 items-center justify-center rounded" style={{ backgroundColor: ok ? `${TONES[grid.tone].hex}55` : "transparent", border: ok ? "none" : "1px dashed #475569" }}>
                            {ok ? "✓" : <span className="text-muted">·</span>}
                            <span className="sr-only">{ok ? "allowed" : "blocked"}</span>
                          </span>
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </Scroll>
            {grid.note && (
              <p className="max-w-56 text-xs leading-5 text-muted">
                <MathText text={grid.note} />
              </p>
            )}
          </div>
        ))}
      </div>
    </MhFigure>
  );
}

/** Probability bars for every token: kept or filtered, the chosen one outlined, and (optionally) the cumulative sum. */
export function Distribution({ tokens, variant }: { tokens: readonly string[]; variant: DistributionVariant }) {
  const order = variant.sorted ? tokens.map((_, i) => i).sort((a, b) => (variant.probabilities[b] ?? 0) - (variant.probabilities[a] ?? 0) || a - b) : tokens.map((_, i) => i);
  const top = Math.max(...variant.probabilities, 1e-9);
  // Cumulative probability of the kept tokens, in drawing order.
  const cumulative = order.reduce<number[]>((sums, i) => [...sums, (sums[sums.length - 1] ?? 0) + ((variant.kept?.[i] ?? true) ? (variant.probabilities[i] ?? 0) : 0)], []);
  return (
    <ol className="flex flex-col gap-1" aria-label="Token probabilities">
      {order.map((i, position) => {
        const p = variant.probabilities[i] ?? 0;
        const kept = variant.kept?.[i] ?? true;
        const running = cumulative[position] ?? 0;
        const crossed = variant.threshold !== undefined && kept && running - p < variant.threshold;
        return (
          <li key={i} className={`grid grid-cols-[4.5rem_1fr_6.5rem] items-center gap-2 font-mono text-xs ${kept ? "" : "opacity-45"}`}>
            <span className={`truncate ${variant.selected === i ? "font-semibold text-emerald-300" : "text-fg"}`}>
              {variant.selected === i ? "▶ " : ""}
              {tokens[i]}
            </span>
            <span className="h-3.5 rounded bg-canvas" aria-hidden="true">
              <span
                className={`block h-3.5 rounded motion-safe:transition-all motion-safe:duration-500 ${variant.selected === i ? "outline-2 outline-emerald-300" : ""}`}
                style={{ width: `${(p / top) * 100}%`, backgroundColor: kept ? TONES.logits.hex : "transparent", border: kept ? "none" : "1px dashed #64748b" }}
              />
            </span>
            <span className="text-right text-muted">
              {kept ? percent(p) : "filtered"}
              {variant.threshold !== undefined && kept && <span className={crossed ? "text-amber-300" : ""}> Σ{percent(running)}</span>}
            </span>
          </li>
        );
      })}
    </ol>
  );
}

function DistributionFigure({ figure }: { figure: Extract<LlmFigure, { kind: "distribution" }> }) {
  const [index, setIndex] = useState(0);
  const variant = figure.variants[index] ?? figure.variants[0];
  if (!variant) return null;
  return (
    <MhFigure caption={figure.caption} {...optional(figure.note)}>
      {figure.variants.length > 1 && <ToggleGroup label="Setting" options={figure.variants.map((v, i) => ({ label: v.label, value: i }))} value={index} onChange={setIndex} />}
      <Distribution tokens={figure.tokens} variant={variant} />
      <p className="text-sm leading-6 text-muted" aria-live="polite">
        <MathText text={variant.note} />
      </p>
    </MhFigure>
  );
}

function GenerationFigure({ figure }: { figure: Extract<LlmFigure, { kind: "generation" }> }) {
  const player = usePlayer(figure.steps.length, 1600);
  const step = figure.steps[player.step] ?? figure.steps[0];
  if (!step) return null;
  const maxTokens = Math.max(...figure.steps.map((s) => s.tokens.length));
  const cache = step.cache;
  return (
    <MhFigure caption={figure.caption} {...optional(figure.note)}>
      <PlayerControls player={player} label={figure.caption} stepLabel={step.newIndex < 0 ? "prompt" : `token ${step.newIndex + 1}`} />
      <ol className="flex flex-wrap gap-1.5" aria-label="Sequence so far">
        {step.tokens.map((token, i) => (
          <li key={i} className={`rounded-md border px-2 py-1 font-mono text-sm motion-safe:transition-colors ${i === step.newIndex ? "border-emerald-400 bg-emerald-400/15 text-emerald-200" : "border-line bg-canvas text-fg"}`}>
            {token}
          </li>
        ))}
      </ol>
      {cache && (
        <div className="flex flex-col gap-1">
          <p className="text-xs text-muted">
            KV cache: {cache.stored} positions reused, {cache.computed} computed now
          </p>
          <div className="flex gap-0.5" role="img" aria-label={`KV cache: ${cache.stored} stored, ${cache.computed} new, of ${maxTokens} slots`}>
            {Array.from({ length: maxTokens }, (_, i) => (
              <span
                key={i}
                className="h-5 w-5 rounded-sm motion-safe:transition-colors"
                style={{ backgroundColor: i < cache.stored ? `${TONES.cache.hex}88` : i < cache.stored + cache.computed ? TONES.output.hex : "transparent", border: "1px solid #334155" }}
              />
            ))}
          </div>
        </div>
      )}
      {step.candidates && (
        <ul className="flex flex-col gap-1" aria-label="Most likely next tokens">
          {step.candidates.map((c) => (
            <li key={c.token} className="grid grid-cols-[4.5rem_1fr_3rem] items-center gap-2 font-mono text-xs">
              <span className="text-fg">{c.token}</span>
              <span className="h-3 rounded bg-canvas" aria-hidden="true">
                <span className="block h-3 rounded" style={{ width: `${c.probability * 100}%`, backgroundColor: TONES.logits.hex }} />
              </span>
              <span className="text-right text-muted">{percent(c.probability)}</span>
            </li>
          ))}
        </ul>
      )}
      <p className="text-sm leading-6 text-muted" aria-live="polite">
        <MathText text={step.note} />
      </p>
    </MhFigure>
  );
}

function BarsFigure({ figure }: { figure: Extract<LlmFigure, { kind: "bars" }> }) {
  const top = Math.max(...figure.groups.map((g) => g.parts.reduce((s, p) => s + p.value, 0)), 1e-9);
  const legend = figure.groups[0]?.parts ?? [];
  return (
    <MhFigure caption={figure.caption} {...optional(figure.note)}>
      <ul className="flex flex-col gap-2">
        {figure.groups.map((group) => {
          const total = group.parts.reduce((s, p) => s + p.value, 0);
          return (
            <li key={group.label} className="grid grid-cols-[minmax(6rem,9rem)_1fr] items-center gap-3 text-xs sm:grid-cols-[10rem_1fr]">
              <span className="text-fg">
                <MathText text={group.label} />
              </span>
              <span className="flex flex-col gap-0.5">
                <span className="flex h-4 overflow-hidden rounded bg-canvas" role="img" aria-label={`${group.label}: ${group.parts.map((p) => `${p.label} ${p.value.toLocaleString("en-US")}`).join(", ")} ${figure.unit}`}>
                  {group.parts.map((part) => (
                    <span key={part.label} className="h-full motion-safe:transition-all motion-safe:duration-500" style={{ width: `${(part.value / top) * 100}%`, backgroundColor: TONES[part.tone].hex }} />
                  ))}
                </span>
                <span className="font-mono text-[11px] text-muted">
                  {total.toLocaleString("en-US")} {figure.unit}
                </span>
              </span>
            </li>
          );
        })}
      </ul>
      <ul className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted">
        {legend.map((part) => (
          <li key={part.label} className="flex items-center gap-1.5">
            <span aria-hidden="true" className="size-2.5 rounded-sm" style={{ backgroundColor: TONES[part.tone].hex }} />
            <MathText text={part.label} />
          </li>
        ))}
      </ul>
    </MhFigure>
  );
}

/** The switch is exhaustive: a new figure kind without a case is a type error. */
export function LlmFigureSwitch({ figure }: { figure: LlmFigure }) {
  switch (figure.kind) {
    case "stages":
      return <StagesFigure figure={figure} />;
    case "vectors":
      return <VectorsFigure figure={figure} />;
    case "curves":
      return <CurvesFigure figure={figure} />;
    case "diagram":
      return <DiagramFigure figure={figure} />;
    case "masks":
      return <MasksFigure figure={figure} />;
    case "distribution":
      return <DistributionFigure figure={figure} />;
    case "generation":
      return <GenerationFigure figure={figure} />;
    case "bars":
      return <BarsFigure figure={figure} />;
  }
}
