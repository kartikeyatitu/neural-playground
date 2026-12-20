"use client";

import { useState } from "react";
import { formatCell, percent } from "@/components/attention/format";
import type { HeadAttentionData } from "@/content/multi-head-attention/figure-types";
import { headStyle, weightFill } from "../palette";
import { HeadName, MathText, MhFigure, Scroll, ToggleGroup, WeightGrid } from "../ui";

type Matrix = readonly (readonly number[])[];
const optional = (note?: string) => (note ? { note } : {});
const tokenOptions = (tokens: readonly string[]) => tokens.map((token, i) => ({ label: token, value: i }));
const headOptions = (count: number) => Array.from({ length: count }, (_, h) => ({ label: headStyle(h).name, value: h, swatch: headStyle(h).hex }));
const WIDE_HEX = "#60a5fa";
const number = (v: number) => formatCell(v, Number.isInteger(v) ? 0 : 2);

/** One query's weights as labelled horizontal bars. */
export function WeightBars({ tokens, weights, hex, label }: { tokens: readonly string[]; weights: readonly number[]; hex: string; label: string }) {
  return (
    <ul className="flex flex-col gap-1" aria-label={label}>
      {weights.map((w, j) => (
        <li key={j} className="grid grid-cols-[2.25rem_1fr_3rem] items-center gap-2 font-mono text-xs">
          <span className="text-muted">{tokens[j]}</span>
          <span className="h-3 rounded-full bg-canvas" aria-hidden="true">
            <span className="block h-3 rounded-full motion-safe:transition-all motion-safe:duration-500" style={{ width: `${w * 100}%`, backgroundColor: hex }} />
          </span>
          <span className="text-right text-fg">{percent(w)}</span>
        </li>
      ))}
    </ul>
  );
}

// ── One wide head versus h narrow heads ───────────────────────────────────────

export function OneVersusManyFigure({
  caption,
  tokens,
  singleScores,
  singleScale,
  single,
  headScores,
  headScale,
  heads,
  note,
}: {
  caption: string;
  tokens: readonly string[];
  singleScores: Matrix;
  singleScale: number;
  single: Matrix;
  headScores: readonly Matrix[];
  headScale: number;
  heads: readonly Matrix[];
  note?: string;
}) {
  const [query, setQuery] = useState(0);
  return (
    <MhFigure caption={caption} {...optional(note)}>
      <ToggleGroup label="Query token" options={tokenOptions(tokens)} value={query} onChange={setQuery} />
      <section className="flex flex-col gap-2 rounded-xl border border-line p-3">
        <h4 className="text-sm font-medium text-fg">
          1. Raw scores add: <MathText text="S = S_1 + S_2" /> (in this controlled example)
        </h4>
        <Scroll label="Raw scores of each head and of the wide head">
          <table className="border-collapse font-mono text-xs">
            <caption className="sr-only">Raw scores for query {tokens[query]}: head 1 plus head 2 equals the wide head</caption>
            <thead>
              <tr className="text-[10px] text-muted">
                <th scope="col" className="pr-3 text-left font-normal">
                  key
                </th>
                <th scope="col" className="px-2 font-normal" style={{ color: headStyle(0).hex }}>
                  <MathText text="S_1" />
                </th>
                <td />
                <th scope="col" className="px-2 font-normal" style={{ color: headStyle(1).hex }}>
                  <MathText text="S_2" />
                </th>
                <td />
                <th scope="col" className="px-2 font-normal" style={{ color: WIDE_HEX }}>
                  S (one head)
                </th>
              </tr>
            </thead>
            <tbody>
              {tokens.map((token, j) => (
                <tr key={token}>
                  <th scope="row" className="pr-3 text-left font-normal text-muted">
                    {token}
                  </th>
                  <td className="px-2 text-center text-fg">{number(headScores[0]?.[query]?.[j] ?? 0)}</td>
                  <td className="text-muted">+</td>
                  <td className="px-2 text-center text-fg">{number(headScores[1]?.[query]?.[j] ?? 0)}</td>
                  <td className="text-muted">=</td>
                  <td className="px-2 text-center font-semibold" style={{ color: WIDE_HEX }}>
                    {number(singleScores[query]?.[j] ?? 0)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </Scroll>
      </section>
      <div className="grid gap-3 md:grid-cols-3">
        <section className="flex flex-col gap-2 rounded-xl border p-3" style={{ borderColor: WIDE_HEX }}>
          <h4 className="text-sm font-medium" style={{ color: WIDE_HEX }}>
            One head, <MathText text="d_k = 8" />
          </h4>
          <p className="text-xs text-muted">
            × 1/√8 = {formatCell(singleScale, 3)}, then <span className="text-fg">one softmax</span> over the summed scores: a single blend.
          </p>
          <WeightBars tokens={tokens} weights={single[query] ?? []} hex={WIDE_HEX} label={`One head: weights of ${tokens[query]}`} />
        </section>
        {heads.map((weights, h) => (
          <section key={h} className={`flex flex-col gap-2 rounded-xl border p-3 ${headStyle(h).border}`}>
            <h4 className="text-sm">
              <HeadName head={h} />, <MathText text="d_k = 4" />
            </h4>
            <p className="text-xs text-muted">
              × 1/√4 = {formatCell(headScale, 3)}, then <span className="text-fg">its own softmax</span>.
            </p>
            <WeightBars tokens={tokens} weights={weights[query] ?? []} hex={headStyle(h).hex} label={`${headStyle(h).name}: weights of ${tokens[query]}`} />
          </section>
        ))}
      </div>
    </MhFigure>
  );
}

// ── Heatmaps side by side ─────────────────────────────────────────────────────

export function HeadHeatmapsFigure({ caption, tokens, heads, note }: { caption: string; tokens: readonly string[]; heads: readonly HeadAttentionData[]; note?: string }) {
  const [query, setQuery] = useState(0);
  return (
    <MhFigure caption={caption} {...optional(note)}>
      <ToggleGroup label="Highlight query" options={tokenOptions(tokens)} value={query} onChange={setQuery} />
      <div className="flex flex-wrap gap-6">
        {heads.map((head, h) => (
          <div key={h} className="flex flex-col gap-2">
            <HeadName head={h} className="text-sm" />
            <Scroll label={`${headStyle(h).name} attention weights`}>
              <WeightGrid label={`${headStyle(h).name} weights`} tokens={tokens} weights={head.weights} hex={headStyle(h).hex} selectedRow={query} />
            </Scroll>
            <p className="text-xs text-muted">
              {tokens[query]} attends most to <span className="font-mono text-fg">{tokens[(head.weights[query] ?? []).indexOf(Math.max(...(head.weights[query] ?? [0])))]}</span>
            </p>
          </div>
        ))}
      </div>
    </MhFigure>
  );
}

// ── Token-to-token arcs ───────────────────────────────────────────────────────

export function ArcsFigure({ caption, tokens, heads, note }: { caption: string; tokens: readonly string[]; heads: readonly HeadAttentionData[]; note?: string }) {
  const [query, setQuery] = useState(0);
  const [visible, setVisible] = useState<"all" | number>("all");
  // A 360-unit canvas capped at 28rem: tokens render at ~12–16 px from mobile to desktop.
  const width = 360;
  const gap = width / (tokens.length + 1);
  const x = (i: number) => gap * (i + 1);
  const shownHeads = heads.map((_, h) => h).filter((h) => visible === "all" || visible === h);
  const describe = shownHeads.map((h) => `${headStyle(h).name}: ${(heads[h]?.weights[query] ?? []).map((w, j) => `${tokens[j]} ${percent(w)}`).join(", ")}`).join("; ");

  return (
    <MhFigure caption={caption} {...optional(note)}>
      <div className="flex flex-wrap gap-4">
        <ToggleGroup label="Query" options={tokenOptions(tokens)} value={query} onChange={setQuery} />
        <ToggleGroup<"all" | number> label="Show" options={[{ label: "both heads", value: "all" }, ...headOptions(heads.length)]} value={visible} onChange={setVisible} />
      </div>
      <svg viewBox={`0 0 ${width} 190`} className="w-full max-w-md self-center" role="img" aria-label={`Attention from ${tokens[query]}. ${describe}`}>
        {shownHeads.map((h) =>
          (heads[h]?.weights[query] ?? []).map((w, j) => {
            const x1 = x(query);
            const x2 = x(j);
            // Head 1 arcs above the tokens, head 2 below; a token attending to itself is a loop beside its box.
            const up = h % 2 === 0;
            const baseline = up ? 82 : 108;
            const lift = Math.max(28, Math.abs(x2 - x1) * 0.5) * (up ? -1 : 1);
            const path =
              j === query
                ? `M ${x1 + 14} ${baseline} c 18 ${up ? -30 : 30} 34 ${up ? -6 : 6} 18 ${up ? 8 : -8}`
                : `M ${x1} ${baseline} Q ${(x1 + x2) / 2} ${baseline + lift} ${x2} ${baseline}`;
            return (
              <path
                key={`${h}-${j}`}
                d={path}
                fill="none"
                stroke={headStyle(h).hex}
                strokeOpacity={0.25 + 0.75 * w}
                strokeWidth={1 + 10 * w}
                strokeLinecap="round"
                className="motion-safe:transition-all motion-safe:duration-500"
              />
            );
          }),
        )}
        {tokens.map((token, i) => (
          <g key={token}>
            <rect x={x(i) - 22} y={83} width={44} height={24} rx={7} fill={i === query ? "#3b82f6" : "#17243a"} stroke="#263449" />
            <text x={x(i)} y={100} textAnchor="middle" className="fill-fg font-mono text-[13px]">
              {token}
            </text>
          </g>
        ))}
      </svg>
      <ul className="flex flex-wrap gap-x-6 gap-y-1 text-xs text-muted">
        {shownHeads.map((h) => (
          <li key={h}>
            <HeadName head={h} /> ({h % 2 === 0 ? "arcs above" : "arcs below"}): {(heads[h]?.weights[query] ?? []).map((w, j) => `${tokens[j]} ${percent(w)}`).join(" · ")}
          </li>
        ))}
      </ul>
    </MhFigure>
  );
}

// ── Softmax in each head ──────────────────────────────────────────────────────

export function HeadSoftmaxFigure({ caption, tokens, heads, note }: { caption: string; tokens: readonly string[]; heads: readonly HeadAttentionData[]; note?: string }) {
  const [query, setQuery] = useState(0);
  return (
    <MhFigure caption={caption} {...optional(note)}>
      <ToggleGroup label="Query token" options={tokenOptions(tokens)} value={query} onChange={setQuery} />
      <div className="grid gap-4 sm:grid-cols-2">
        {heads.map((head, h) => {
          const scores = head.scaledScores[query] ?? [];
          const weights = head.weights[query] ?? [];
          return (
            <section key={h} className="flex flex-col gap-2 rounded-xl border border-line p-3">
              <HeadName head={h} className="text-sm" />
              <table className="w-full border-collapse font-mono text-xs">
                <caption className="sr-only">
                  {headStyle(h).name}: scaled scores, softmax numerators and weights of {tokens[query]}
                </caption>
                <thead>
                  <tr className="text-[10px] text-muted">
                    <th scope="col" className="text-left font-normal">
                      key
                    </th>
                    <th scope="col" className="text-right font-normal">
                      s = score × {formatCell(head.scale, 2)}
                    </th>
                    <th scope="col" className="text-right font-normal">
                      e<sup>s − max</sup>
                    </th>
                    <th scope="col" className="text-right font-normal">
                      weight
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {scores.map((s, j) => (
                    <tr key={j}>
                      <th scope="row" className="text-left font-normal text-muted">
                        {tokens[j]}
                      </th>
                      <td className="text-right text-fg">{formatCell(s, 2)}</td>
                      <td className="text-right text-muted">{formatCell(head.exponentials[query]?.[j] ?? 0, 3)}</td>
                      <td className="text-right font-semibold" style={{ color: headStyle(h).hex }}>
                        {formatCell(weights[j] ?? 0, 3)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <WeightBars tokens={tokens} weights={weights} hex={headStyle(h).hex} label={`${headStyle(h).name} weights`} />
            </section>
          );
        })}
      </div>
    </MhFigure>
  );
}

// ── Comparing two heads ───────────────────────────────────────────────────────

export function HeadCompareFigure({
  caption,
  tokens,
  heads,
  difference,
  maxEntropy,
  note,
}: {
  caption: string;
  tokens: readonly string[];
  heads: readonly HeadAttentionData[];
  difference: Matrix;
  maxEntropy: number;
  note?: string;
}) {
  const [view, setView] = useState<"focus" | "difference">("focus");
  return (
    <MhFigure caption={caption} {...optional(note)}>
      <ToggleGroup<"focus" | "difference">
        label="Compare by"
        options={[
          { label: "focus (entropy)", value: "focus" },
          { label: "difference |A₁ − A₂|", value: "difference" },
        ]}
        value={view}
        onChange={setView}
      />
      {view === "focus" ? (
        <div className="flex flex-col gap-3">
          <p className="text-xs leading-5 text-muted">
            Entropy measures how spread out one query&rsquo;s weights are, in bits: <span className="text-fg">0</span> = all weight on a single key;{" "}
            <span className="text-fg">{formatCell(maxEntropy, 2)}</span> = log₂ {tokens.length}, weight spread evenly over all {tokens.length} keys. A shorter bar is a more
            focused head. It says nothing about which head is more useful.
          </p>
          <Scroll label="Entropy per query and head">
            <table className="w-full min-w-[20rem] max-w-xl border-collapse text-xs">
              <caption className="sr-only">Entropy of each query&rsquo;s weights, per head</caption>
              <thead>
                <tr className="text-[10px] text-muted">
                  <th scope="col" className="text-left font-normal">
                    query
                  </th>
                  {heads.map((_, h) => (
                    <th key={h} scope="col" className="text-left font-normal">
                      <HeadName head={h} />
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {tokens.map((token, i) => (
                  <tr key={token}>
                    <th scope="row" className="py-1 text-left font-mono font-normal text-muted">
                      {token}
                    </th>
                    {heads.map((head, h) => {
                      const e = head.entropy[i] ?? 0;
                      return (
                        <td key={h} className="py-1 pr-3">
                          <div className="flex items-center gap-2">
                            <span className="h-2.5 flex-1 rounded-full bg-canvas" aria-hidden="true">
                              <span className="block h-2.5 rounded-full" style={{ width: `${(e / maxEntropy) * 100}%`, backgroundColor: headStyle(h).hex }} />
                            </span>
                            <span className="w-16 whitespace-nowrap font-mono text-fg">{formatCell(e, 2)} bits</span>
                          </div>
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </Scroll>
        </div>
      ) : (
        <div className="flex flex-col gap-2">
          <p className="text-xs leading-5 text-muted">
            Each cell is how differently the two heads weigh one key for one query: <span className="text-fg">0</span> = both heads give it the same weight;{" "}
            <span className="text-fg">1</span> = one head puts all its weight there and the other none. Large values show where the heads gather different information.
          </p>
          <Scroll label="Difference between the heads' weights">
            <table className="border-collapse text-center font-mono text-xs">
              <caption className="sr-only">Absolute difference between head 1 and head 2 weights: rows are queries, columns are keys</caption>
              <thead>
                <tr>
                  <td className="px-1 text-left font-sans text-[10px] text-muted">q ↓ k →</td>
                  {tokens.map((token) => (
                    <th key={token} scope="col" className="min-w-11 px-1 text-[10px] font-normal text-muted">
                      {token}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {difference.map((row, i) => (
                  <tr key={i}>
                    <th scope="row" className="px-1.5 text-left text-[10px] font-normal text-muted">
                      {tokens[i]}
                    </th>
                    {row.map((d, j) => (
                      <td key={j} className={`h-9 px-1 ${d > 0.5 ? "font-semibold text-canvas" : "text-fg"}`} style={{ backgroundColor: weightFill("#e2e8f0", d) }}>
                        {formatCell(d, 2)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </Scroll>
        </div>
      )}
    </MhFigure>
  );
}

// ── One mask for every head ───────────────────────────────────────────────────

export function MasksFigure({
  caption,
  tokens,
  variants,
  note,
}: {
  caption: string;
  tokens: readonly string[];
  variants: readonly {
    label: string;
    allowed: readonly (readonly boolean[])[];
    heads: readonly Matrix[];
    fullyMaskedRows: readonly boolean[];
    identicalAcrossHeads: boolean;
    remark?: string;
  }[];
  note?: string;
}) {
  const [index, setIndex] = useState(0);
  const variant = variants[index] ?? variants[0];
  if (!variant) return null;
  const fullyMasked = variant.fullyMaskedRows.map((masked, i) => (masked ? tokens[i] : null)).filter((t): t is string => t !== null);
  return (
    <MhFigure caption={caption} {...optional(note)}>
      <ToggleGroup label="Mask" options={variants.map((v, i) => ({ label: v.label, value: i }))} value={index} onChange={setIndex} />
      <div className="flex flex-wrap gap-6">
        <div className="flex flex-col gap-2">
          <span className="text-sm text-fg">The mask (shared by every head)</span>
          <table className="border-collapse text-center font-mono text-xs">
            <caption className="sr-only">Mask: ✓ may attend, ✗ blocked; rows are queries, columns are keys</caption>
            <thead>
              <tr>
                <td className="px-1 text-left font-sans text-[10px] text-muted">q ↓ k →</td>
                {tokens.map((token) => (
                  <th key={token} scope="col" className="min-w-9 px-1 text-[10px] font-normal text-muted">
                    {token}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {variant.allowed.map((row, i) => (
                <tr key={i}>
                  <th scope="row" className="px-1.5 text-left text-[10px] font-normal text-muted">
                    {tokens[i]}
                  </th>
                  {row.map((ok, j) => (
                    <td key={j} className={`h-9 px-1 ${ok ? "bg-emerald-400/15 text-emerald-300" : "bg-canvas text-muted"}`}>
                      {ok ? "✓" : "✗"}
                      <span className="sr-only">{ok ? " allowed" : " blocked"}</span>
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {variant.heads.map((weights, h) => (
          <div key={h} className="flex flex-col gap-2">
            <HeadName head={h} className="text-sm" />
            <Scroll label={`${headStyle(h).name} weights with this mask`}>
              <WeightGrid label={`${headStyle(h).name} weights`} tokens={tokens} weights={weights} hex={headStyle(h).hex} allowed={variant.allowed} fullyMasked={variant.fullyMaskedRows} />
            </Scroll>
          </div>
        ))}
      </div>
      <div aria-live="polite" className="flex flex-col gap-2">
        {fullyMasked.length > 0 && (
          <p className="rounded-lg border border-red-400/50 bg-red-400/10 px-3 py-2 text-xs text-fg">
            <span className="font-semibold">Fully masked:</span> query {fullyMasked.join(", ")} may attend to no key. Softmax over nothing is undefined, so the library returns
            all-zero weights and outputs for it in every head and flags the row.
          </p>
        )}
        {variant.remark && (
          <p className="rounded-lg border border-amber-400/50 bg-amber-400/10 px-3 py-2 text-xs text-fg">
            <span className="font-semibold">Why the heads look identical here:</span> {variant.remark}
          </p>
        )}
      </div>
    </MhFigure>
  );
}
