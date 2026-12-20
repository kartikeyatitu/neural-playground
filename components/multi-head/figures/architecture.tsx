"use client";

import { Fragment, useState, type ReactNode } from "react";
import { ROLE_STYLE } from "@/components/attention/format";
import { kvHeadForQueryHead } from "@/content/multi-head-attention/derived";
import type { FigureStage, HeadPipelineData } from "@/content/multi-head-attention/figure-types";
import { headStyle } from "../palette";
import { HeadName, MathText, MhFigure, MiniMatrix, PlayerControls, Shape, ToggleGroup, usePlayer } from "../ui";

const optional = (note?: string) => (note ? { note } : {});
type Matrix = readonly (readonly number[])[];

function Box({ children, className = "", highlight = false }: { children: ReactNode; className?: string; highlight?: boolean }) {
  return (
    <div className={`rounded-xl border px-3 py-2 text-center text-xs leading-5 ${highlight ? "border-accent bg-accent/15 text-fg" : "border-line bg-canvas text-muted"} ${className}`}>
      {children}
    </div>
  );
}

const Down = () => (
  <span aria-hidden="true" className="text-center text-muted">
    ↓
  </span>
);
const Right = () => (
  <span aria-hidden="true" className="px-0.5 text-muted">
    →
  </span>
);

// ── Hero ──────────────────────────────────────────────────────────────────────

export function HeroFigure({ caption, tokens, heads, note }: { caption: string; tokens: readonly string[]; heads: readonly Matrix[]; note?: string }) {
  return (
    <MhFigure caption={caption} {...optional(note)}>
      <div className="flex flex-wrap items-center justify-center gap-x-3 gap-y-4">
        <div className="flex flex-col items-center gap-1">
          <span className="flex gap-1">
            {tokens.map((t) => (
              <span key={t} className="rounded-md border border-line bg-canvas px-2 py-1 font-mono text-xs text-fg">
                {t}
              </span>
            ))}
          </span>
          <span className="text-[11px] text-muted">the same tokens</span>
        </div>
        <Right />
        <div className="flex gap-4">
          {heads.map((weights, h) => (
            <div key={h} className={`flex flex-col items-center gap-1.5 rounded-xl border p-2.5 ${headStyle(h).border} ${headStyle(h).fill}`}>
              <HeadName head={h} className="text-xs" />
              <MiniMatrix name={`A_${h + 1}`} values={weights} hex={headStyle(h).hex} cell={16} max={1} />
            </div>
          ))}
        </div>
        <Right />
        <Box className="whitespace-nowrap">
          <MathText text="Concat · W^O" />
        </Box>
        <Right />
        <Box highlight className="whitespace-nowrap">
          one output per token
        </Box>
      </div>
    </MhFigure>
  );
}

// ── Single head versus h heads ────────────────────────────────────────────────

const SUBSCRIPTS = ["₀", "₁", "₂", "₃", "₄", "₅", "₆", "₇", "₈", "₉"];
/** 1-based subscript for head index i: head 0 → “₁”. */
function sub(head: number): string {
  return String(head + 1)
    .split("")
    .map((digit) => SUBSCRIPTS[Number(digit)] ?? digit)
    .join("");
}

export function ArchitectureFigure({ caption, heads, note }: { caption: string; heads: number; note?: string }) {
  const shown = Math.min(heads, 4);
  return (
    <MhFigure caption={caption} {...optional(note)}>
      <div className="grid gap-4 md:grid-cols-[1fr_2fr]">
        <section aria-label="One attention head" className="flex flex-col gap-2 rounded-2xl border border-line p-3">
          <h4 className="text-sm font-medium text-fg">One head</h4>
          <Box>
            X <Shape dims={["n", "dModel"]} />
          </Box>
          <Down />
          <div className="grid grid-cols-3 gap-1.5">
            {(["query", "key", "value"] as const).map((role) => (
              <Box key={role} className={ROLE_STYLE[role].border}>
                <span className={ROLE_STYLE[role].text}>{role === "query" ? "Q" : role === "key" ? "K" : "V"}</span>
              </Box>
            ))}
          </div>
          <Down />
          <Box>
            <MathText text="softmax(Q·K^T / √d_k)·V" />
          </Box>
          <Down />
          <Box>
            one distribution per query
            <br />
            output <Shape dims={["n", "dV"]} />
          </Box>
        </section>

        <section aria-label={`${heads} attention heads`} className="flex flex-col gap-2 rounded-2xl border border-line p-3">
          <h4 className="text-sm font-medium text-fg">{heads} heads</h4>
          <Box>
            X <Shape dims={["n", "dModel"]} /> — the same input for every head
          </Box>
          <Down />
          <ul className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            {Array.from({ length: shown }, (_, head) => (
              <li key={head} className={`flex min-w-0 flex-col items-center gap-1.5 rounded-xl border p-2 ${headStyle(head).border} ${headStyle(head).fill}`}>
                <HeadName head={head} className="whitespace-nowrap text-xs" />
                <div className="flex gap-2 font-mono text-[11px]">
                  <span className={ROLE_STYLE.query.text}>Q{sub(head)}</span>
                  <span className={ROLE_STYLE.key.text}>K{sub(head)}</span>
                  <span className={ROLE_STYLE.value.text}>V{sub(head)}</span>
                </div>
                <span className="text-[11px] text-muted">attention</span>
                <span className="font-mono text-[11px] text-fg">head{sub(head)}</span>
                <Shape dims={["n", "dV"]} />
              </li>
            ))}
          </ul>
          {heads > shown && <p className="text-center text-xs text-muted">… and {heads - shown} more</p>}
          <Down />
          <Box>
            Concat(head₁ … head{sub(heads - 1)}) <Shape dims={["n", ["heads", "dV"]]} />
          </Box>
          <Down />
          <Box highlight>
            <MathText text="· W^O" /> → output <Shape dims={["n", "dModel"]} />
          </Box>
        </section>
      </div>
    </MhFigure>
  );
}

// ── Parallel pipelines with real tensors ──────────────────────────────────────

const ROLE_HEX = { query: "#38bdf8", key: "#34d399", value: "#a78bfa" } as const;

export function ParallelFigure({
  caption,
  tokens,
  heads,
  concatenated,
  output,
  stages,
  note,
}: {
  caption: string;
  tokens: readonly string[];
  heads: readonly HeadPipelineData[];
  concatenated: Matrix;
  output: Matrix;
  stages: readonly FigureStage[];
  note?: string;
}) {
  const player = usePlayer(stages.length);
  const current = stages[player.step];
  const perHead = stages.length - 2; // the last two stages (Concat, W^O) happen once, after every head
  const look = (index: number) => (index === player.step ? "opacity-100 ring-2 ring-fg" : index < player.step ? "opacity-100" : "opacity-25");
  const joined = player.step >= perHead;

  const stageContent = (data: HeadPipelineData, h: number, index: number) => {
    const hex = headStyle(h).hex;
    switch (index) {
      case 0:
        return (
          <span className="flex gap-1.5">
            <MiniMatrix name={`Q_${h + 1}`} values={data.query} hex={ROLE_HEX.query} cell={8} />
            <MiniMatrix name={`K_${h + 1}`} values={data.key} hex={ROLE_HEX.key} cell={8} />
            <MiniMatrix name={`V_${h + 1}`} values={data.value} hex={ROLE_HEX.value} cell={8} />
          </span>
        );
      case 1:
        return <MiniMatrix name={`S_${h + 1}`} values={data.scores} hex={hex} cell={11} />;
      case 2:
        return <MiniMatrix name={`A_${h + 1}`} values={data.weights} hex={hex} cell={11} max={1} />;
      default:
        return <MiniMatrix name={`head_${h + 1}`} values={data.output} hex={hex} cell={9} />;
    }
  };

  return (
    <MhFigure caption={caption} {...optional(note)}>
      <PlayerControls player={player} label="Parallel heads" stepLabel={current ? `${current.label}: ${current.detail}` : ""} />
      <div className="flex flex-col gap-3">
        {heads.map((data, h) => (
          <section key={h} aria-label={`${headStyle(h).name} pipeline`} className={`flex flex-col gap-2 rounded-xl border p-2.5 ${headStyle(h).border}`}>
            <HeadName head={h} className="text-xs" />
            <ol className="flex flex-wrap items-start gap-x-1 gap-y-2">
              {stages.slice(0, perHead).map((stage, i) => (
                <Fragment key={stage.label}>
                  {i > 0 && <Right />}
                  <li className={`flex flex-col items-center gap-1 rounded-lg bg-canvas/60 p-1.5 motion-safe:transition-opacity motion-safe:duration-500 ${look(i)}`}>
                    <span className="text-[10px] text-muted">
                      <MathText text={stage.label} />
                    </span>
                    {stageContent(data, h, i)}
                  </li>
                </Fragment>
              ))}
            </ol>
          </section>
        ))}
        <section aria-label="Combining the heads" className="flex flex-wrap items-center gap-x-3 gap-y-2 rounded-xl border border-line p-2.5">
          <div className={`flex flex-col items-center gap-1 rounded-lg p-1.5 motion-safe:transition-opacity motion-safe:duration-500 ${look(perHead)}`}>
            <span className="text-[10px] text-muted">
              {stages[perHead]?.label} <MathText text="[n × h·d_v]" />
            </span>
            <span className="flex" aria-label={heads.map((_, h) => `head ${h + 1}`).join(" then ")}>
              {heads.map((data, h) => (
                <span
                  key={h}
                  className="motion-safe:transition-all motion-safe:duration-700"
                  style={{ transform: joined ? "translate(0, 0)" : `translate(${h === 0 ? -24 : 24}px, -18px)`, opacity: joined ? 1 : 0.15 }}
                >
                  <MiniMatrix name={`head_${h + 1}`} values={data.output} hex={headStyle(h).hex} cell={9} showLabel={false} />
                </span>
              ))}
            </span>
            <span className="whitespace-nowrap font-mono text-[10px] text-muted">
              <MathText text={heads.map((_, h) => `head_${h + 1}`).join(" | ")} /> {concatenated.length}×{concatenated[0]?.length ?? 0}
            </span>
          </div>
          <Right />
          <div className={`flex flex-col items-center gap-1 rounded-lg p-1.5 motion-safe:transition-opacity motion-safe:duration-500 ${look(perHead + 1)}`}>
            <span className="text-[10px] text-muted">
              <MathText text={stages[perHead + 1]?.label ?? ""} />
            </span>
            <MiniMatrix name="output" values={output} hex="#60a5fa" cell={9} />
          </div>
          <span className="sr-only">
            Concatenated: {concatenated.length} rows of {concatenated[0]?.length ?? 0} numbers, one row per token ({tokens.join(", ")}).
          </span>
        </section>
      </div>
    </MhFigure>
  );
}

// ── Where position information enters ─────────────────────────────────────────

function Chip({ children, tone = "neutral" }: { children: ReactNode; tone?: "neutral" | "position" | "value" }) {
  const toneClass = { neutral: "border-line text-muted", position: "border-accent text-fg bg-accent/15", value: "border-dashed border-violet-400 text-violet-200" }[tone];
  return <span className={`whitespace-nowrap rounded-lg border px-2 py-1 text-xs ${toneClass}`}>{children}</span>;
}

export function PositionPathsFigure({ caption, heads, note }: { caption: string; heads: number; note?: string }) {
  return (
    <MhFigure caption={caption} {...optional(note)}>
      <section className="flex flex-col gap-2">
        <h4 className="text-sm font-medium text-fg">Learned or sinusoidal: added once, before any head exists</h4>
        <div className="flex flex-wrap items-center gap-1.5">
          <Chip>embeddings E</Chip>
          <Chip tone="position">+ P</Chip>
          <Right />
          <Chip>X</Chip>
          <Right />
          <Chip>packed X·W</Chip>
          <Right />
          <Chip>split into {heads} heads</Chip>
          <Right />
          <Chip>attention per head</Chip>
        </div>
      </section>
      <section className="flex flex-col gap-2">
        <h4 className="text-sm font-medium text-fg">RoPE: inside every head, after the split</h4>
        <div className="flex flex-wrap items-center gap-2">
          <Chip>X = E</Chip>
          <Right />
          <Chip>packed X·W</Chip>
          <Right />
          <Chip>split</Chip>
          <Right />
          <ul className="grid grid-cols-[auto_auto_auto] items-center gap-x-1.5 gap-y-1.5 rounded-xl border border-line p-2" aria-label="Branches inside head i">
            {(
              [
                ["query", "Q_i", "rotate by position", "Q_i'"],
                ["key", "K_i", "rotate by position", "K_i'"],
                ["value", "V_i", "bypass: unchanged", "V_i"],
              ] as const
            ).map(([role, from, action, to]) => (
              <li key={role} className="contents">
                <span className={`font-mono text-xs ${ROLE_STYLE[role].text}`}>
                  <MathText text={from} />
                </span>
                <Chip tone={role === "value" ? "value" : "position"}>{action}</Chip>
                <span className={`font-mono text-xs ${ROLE_STYLE[role].text}`}>
                  <MathText text={to} />
                </span>
              </li>
            ))}
          </ul>
          <Right />
          <Chip>
            <MathText text="softmax(Q_i'·K_i'^T / √d_k)·V_i" />
          </Chip>
        </div>
      </section>
    </MhFigure>
  );
}

// ── The Transformer block: Post-LN and Pre-LN, with a zoom ────────────────────

type BlockItem = { kind: "io"; label: string } | { kind: "box"; label: string; mha?: true } | { kind: "add" } | { kind: "dot" };
const LAYOUTS: Record<"post" | "pre", { items: readonly BlockItem[]; residuals: readonly (readonly [number, number])[] }> = {
  post: {
    items: [
      { kind: "io", label: "x (token vectors + positions)" },
      { kind: "dot" },
      { kind: "box", label: "Multi-head attention", mha: true },
      { kind: "add" },
      { kind: "box", label: "LayerNorm" },
      { kind: "dot" },
      { kind: "box", label: "Feed-forward network" },
      { kind: "add" },
      { kind: "box", label: "LayerNorm" },
      { kind: "io", label: "to the next block" },
    ],
    residuals: [
      [1, 3],
      [5, 7],
    ],
  },
  pre: {
    items: [
      { kind: "io", label: "x (token vectors + positions)" },
      { kind: "dot" },
      { kind: "box", label: "LayerNorm" },
      { kind: "box", label: "Multi-head attention", mha: true },
      { kind: "add" },
      { kind: "dot" },
      { kind: "box", label: "LayerNorm" },
      { kind: "box", label: "Feed-forward network" },
      { kind: "add" },
      { kind: "io", label: "to the next block" },
    ],
    residuals: [
      [1, 4],
      [5, 8],
    ],
  },
};

const HEIGHT: Record<BlockItem["kind"], number> = { io: 26, box: 34, add: 22, dot: 6 };
const GAP = 16;
const CX = 140;
const RX = 270;

export function BlockFigure({ caption, heads, note }: { caption: string; heads: number; note?: string }) {
  const [norm, setNorm] = useState<"post" | "pre">("post");
  const [zoom, setZoom] = useState(false);
  const { items, residuals } = LAYOUTS[norm];
  // Vertical layout: each item's centre, top to bottom.
  const centres: number[] = [];
  let y = 8;
  for (const item of items) {
    centres.push(y + HEIGHT[item.kind] / 2);
    y += HEIGHT[item.kind] + GAP;
  }
  const height = y;
  const name = norm === "post" ? "Post-LN" : "Pre-LN";

  return (
    <MhFigure caption={caption} {...optional(note)}>
      <div className="flex flex-wrap gap-3">
        <ToggleGroup<"post" | "pre">
          label="Arrangement"
          options={[
            { label: "Post-LN (original)", value: "post" },
            { label: "Pre-LN", value: "pre" },
          ]}
          value={norm}
          onChange={setNorm}
        />
        <button
          type="button"
          aria-pressed={zoom}
          onClick={() => setZoom(!zoom)}
          className={`rounded-lg border px-2.5 py-1 text-xs focus-visible:outline-2 focus-visible:outline-accent ${zoom ? "border-accent bg-accent/20 text-fg" : "border-line text-muted hover:text-fg"}`}
        >
          {zoom ? "Hide the inside of multi-head attention" : "Zoom into multi-head attention"}
        </button>
      </div>
      <div className={`grid items-start gap-4 ${zoom ? "lg:grid-cols-[minmax(0,22rem)_1fr]" : ""}`}>
        <div className="flex flex-col gap-1">
          <p className="font-mono text-xs text-amber-300">{name} block</p>
          <svg
            viewBox={`0 0 300 ${height}`}
            className="w-full max-w-sm"
            role="img"
            aria-label={`${name} Transformer block: ${items
              .map((item) => (item.kind === "box" || item.kind === "io" ? item.label : item.kind === "add" ? "add the residual" : ""))
              .filter(Boolean)
              .join(", then ")}. Each residual path carries the sub-layer's input around it into the addition.`}
          >
            <defs>
              <marker id="block-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
                <path d="M0 0 L8 4 L0 8 z" fill="#94a3b8" />
              </marker>
              <marker id="block-arrow-residual" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
                <path d="M0 0 L8 4 L0 8 z" fill="#fbbf24" />
              </marker>
            </defs>
            {/* The main path, item to item. */}
            {items.slice(1).map((item, i) => {
              const fromItem = items[i];
              const from = (centres[i] ?? 0) + (fromItem ? HEIGHT[fromItem.kind] / 2 : 0);
              const to = (centres[i + 1] ?? 0) - HEIGHT[item.kind] / 2;
              return <line key={`m${i}`} x1={CX} y1={from} x2={CX} y2={to - 1} stroke="#94a3b8" strokeWidth={1.5} markerEnd={item.kind === "dot" ? undefined : "url(#block-arrow)"} />;
            })}
            {/* Residual paths: from the branch point, around the sub-layer, into the addition from the side. */}
            {residuals.map(([fromIndex, toIndex], r) => {
              const y1 = centres[fromIndex] ?? 0;
              const y2 = centres[toIndex] ?? 0;
              return (
                <g key={`r${r}`}>
                  <path d={`M ${CX} ${y1} H ${RX} V ${y2} H ${CX + 13}`} fill="none" stroke="#fbbf24" strokeWidth={1.8} strokeDasharray="5 3" markerEnd="url(#block-arrow-residual)" />
                  <text x={RX + 6} y={(y1 + y2) / 2} className="fill-amber-300 text-[10px]" transform={`rotate(90 ${RX + 6} ${(y1 + y2) / 2})`} textAnchor="middle">
                    residual
                  </text>
                </g>
              );
            })}
            {items.map((item, i) => {
              const cy = centres[i] ?? 0;
              if (item.kind === "dot") return <circle key={i} cx={CX} cy={cy} r={3.5} fill="#fbbf24" />;
              if (item.kind === "add")
                return (
                  <g key={i}>
                    <circle cx={CX} cy={cy} r={11} fill="#0b1120" stroke="#fbbf24" strokeWidth={1.5} />
                    <text x={CX} y={cy + 4.5} textAnchor="middle" className="fill-amber-300 text-[14px] font-semibold">
                      +
                    </text>
                  </g>
                );
              if (item.kind === "io")
                return (
                  <text key={i} x={CX} y={cy + 4} textAnchor="middle" className="fill-muted text-[12px]">
                    {item.label}
                  </text>
                );
              const isMha = item.mha === true;
              return (
                <g key={i}>
                  <rect
                    x={CX - 95}
                    y={cy - 17}
                    width={190}
                    height={34}
                    rx={8}
                    fill={isMha ? "#1e3a8a" : "#0b1120"}
                    stroke={isMha ? (zoom ? "#fbbf24" : "#3b82f6") : "#263449"}
                    strokeWidth={isMha && zoom ? 2.5 : 1.5}
                  />
                  <text x={CX} y={cy + 4} textAnchor="middle" className={`${isMha ? "fill-fg font-semibold" : "fill-muted"} text-[12px]`}>
                    {item.label}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>
        {zoom && <MhaZoom heads={heads} />}
      </div>
      <p className="text-xs text-muted" aria-live="polite">
        {norm === "post"
          ? "Post-LN: each sub-layer's output is added to its input, then normalised: LayerNorm(x + Sublayer(x))."
          : "Pre-LN: the input is normalised before the sub-layer, and the residual adds the un-normalised input: x + Sublayer(LayerNorm(x)). Pre-LN models usually add one final LayerNorm after the last block."}
      </p>
    </MhFigure>
  );
}

function MhaZoom({ heads }: { heads: number }) {
  return (
    <section aria-label="Inside multi-head attention" className="flex flex-col gap-2 rounded-xl border-2 border-amber-400/70 p-3">
      <h4 className="text-sm font-medium text-fg">Inside multi-head attention</h4>
      <Box>
        x <Shape dims={["n", "dModel"]} />
      </Box>
      <Down />
      <Box>
        packed projections <MathText text="X·W_Q, X·W_K, X·W_V" />, split into {heads} heads
      </Box>
      <Down />
      <div className="grid gap-2" style={{ gridTemplateColumns: `repeat(${heads}, minmax(0, 1fr))` }}>
        {Array.from({ length: heads }, (_, h) => (
          <div key={h} className={`flex flex-col items-center gap-1 rounded-lg border p-2 text-[11px] ${headStyle(h).border} ${headStyle(h).fill}`}>
            <HeadName head={h} className="text-xs" />
            <span className="text-center text-muted">
              <MathText text={`softmax(Q_${h + 1}·K_${h + 1}^T / √d_k)·V_${h + 1}`} />
            </span>
          </div>
        ))}
      </div>
      <Down />
      <Box>
        Concat <Shape dims={["n", ["heads", "dV"]]} />
      </Box>
      <Down />
      <Box highlight>
        <MathText text="· W^O" /> → <Shape dims={["n", "dModel"]} />
      </Box>
    </section>
  );
}

// ── Multi-head, grouped-query and multi-query attention ───────────────────────

export function KvSharingFigure({
  caption,
  queryHeads,
  dK,
  options,
  note,
}: {
  caption: string;
  queryHeads: number;
  dK: number;
  options: readonly { kvHeads: number; label: string; cacheValuesPerToken: number }[];
  note?: string;
}) {
  const [kvHeads, setKvHeads] = useState(options[0]?.kvHeads ?? queryHeads);
  const option = options.find((o) => o.kvHeads === kvHeads) ?? options[0];
  const full = options[0]?.cacheValuesPerToken ?? 1;
  const width = 400;
  const x = (i: number, count: number) => ((i + 0.5) * width) / count;

  return (
    <MhFigure caption={caption} {...optional(note)}>
      <ToggleGroup label="Key/value heads" options={options.map((o) => ({ label: o.label, value: o.kvHeads }))} value={kvHeads} onChange={setKvHeads} />
      {/* Capped at 32rem: the 12-unit labels then render between about 10 and 15 px, like the surrounding text. */}
      <svg viewBox={`0 0 ${width} 156`} className="w-full max-w-lg" role="img" aria-label={`${queryHeads} query heads sharing ${kvHeads} key/value heads`}>
        <text x={2} y={12} className="fill-muted text-[12px]">
          query heads
        </text>
        {Array.from({ length: queryHeads }, (_, q) => {
          const kv = kvHeadForQueryHead(q, queryHeads, kvHeads);
          return <line key={`l${q}`} x1={x(q, queryHeads)} y1={44} x2={x(kv, kvHeads)} y2={112} stroke={headStyle(kv).hex} strokeWidth={2} />;
        })}
        {Array.from({ length: queryHeads }, (_, q) => (
          <g key={`q${q}`}>
            <rect x={x(q, queryHeads) - 19} y={20} width={38} height={24} rx={6} fill="#0b1120" stroke="#38bdf8" />
            <text x={x(q, queryHeads)} y={36} textAnchor="middle" className="fill-sky-300 font-mono text-[12px]">
              Q{q + 1}
            </text>
          </g>
        ))}
        {Array.from({ length: kvHeads }, (_, k) => (
          <g key={`k${k}`}>
            <rect x={x(k, kvHeads) - 21} y={112} width={42} height={24} rx={6} fill="#0b1120" stroke={headStyle(k).hex} />
            <text x={x(k, kvHeads)} y={128} textAnchor="middle" className="fill-fg font-mono text-[12px]">
              KV{k + 1}
            </text>
          </g>
        ))}
        <text x={2} y={152} className="fill-muted text-[12px]">
          key/value heads (KVᵢ = one key head + one value head)
        </text>
      </svg>
      {option && (
        <div className="flex flex-col gap-1.5">
          <p className="text-sm text-muted">
            Key/value cache per token, per layer: 2 × {option.kvHeads} × <MathText text="d_k" /> ({dK}) ={" "}
            <span className="font-mono font-semibold text-fg">{option.cacheValuesPerToken.toLocaleString("en-US")}</span> numbers
            {option.cacheValuesPerToken < full && <> — {Math.round((option.cacheValuesPerToken / full) * 100)}% of multi-head attention</>}.
          </p>
          <div className="h-3 w-full rounded-full bg-canvas" aria-hidden="true">
            <div className="h-3 rounded-full bg-accent motion-safe:transition-all motion-safe:duration-500" style={{ width: `${(option.cacheValuesPerToken / full) * 100}%` }} />
          </div>
        </div>
      )}
    </MhFigure>
  );
}
