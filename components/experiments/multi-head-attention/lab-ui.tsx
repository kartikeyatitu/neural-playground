"use client";

import type { ReactNode } from "react";
import { pillClass } from "@/components/experiments/tokenization/lab-ui";
import { formatCell, percent } from "@/components/attention/format";
import { headStyle, tint } from "@/components/multi-head/palette";
import { MathText, Scroll } from "@/components/multi-head/ui";

/**
 * Small visual building blocks of the Multi-Head Attention Lab. They draw data they are given and
 * compute nothing beyond layout: every number comes from lib/attention through the *-state modules.
 */

/** 1,536 → “1.5 KB”; binary units (1 KB = 1,024 bytes). */
export function formatBytes(bytes: number): string {
  const units = ["bytes", "KB", "MB", "GB", "TB"];
  let value = bytes;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit++;
  }
  return unit === 0 ? `${value.toLocaleString("en-US")} bytes` : `${value.toFixed(value >= 100 ? 0 : 1)} ${units[unit]}`;
}

export const number = (value: number, digits = 2) => formatCell(value, Number.isInteger(value) ? 0 : digits);
/** A factor inside a written sum: negatives in parentheses. */
export const factor = (value: number, digits = 2) => (value < 0 ? `(${number(value, digits)})` : number(value, digits));
export const headOptions = (count: number) => Array.from({ length: count }, (_, h) => ({ label: headStyle(h).name, value: h, swatch: headStyle(h).hex }));
export const tokenOptions = (tokens: readonly string[]) => tokens.map((token, i) => ({ label: token, value: i }));

/**
 * One query's attention as arcs to every key (any number of tokens). Stroke width and opacity grow
 * with the weight; blocked keys get a dashed grey stub and a ✗; a fully masked query gets no arcs.
 * The accessible name lists every weight; the query is chosen with the buttons beside the drawing.
 */
export function TokenArcs({
  tokens,
  weights,
  allowed,
  query,
  hex,
  label,
}: {
  tokens: readonly string[];
  weights: readonly number[];
  allowed?: readonly boolean[];
  query: number;
  hex: string;
  label: string;
}) {
  const width = Math.max(300, 56 * tokens.length + 40);
  const gap = width / (tokens.length + 1);
  const x = (i: number) => gap * (i + 1);
  const baseline = 92;
  const description = weights.map((w, j) => `${tokens[j]} ${allowed?.[j] === false ? "blocked" : percent(w)}`).join(", ");
  return (
    <Scroll label={`${label}: connections`}>
    <svg viewBox={`0 0 ${width} 130`} className="w-full" style={{ maxWidth: width * 1.3, minWidth: width }} role="img" aria-label={`${label}: attention from ${tokens[query]} — ${description}`}>
      {weights.map((w, j) => {
        const x1 = x(query);
        const x2 = x(j);
        const blocked = allowed?.[j] === false;
        if (j === query) {
          return blocked ? null : (
            <path key={j} d={`M ${x1 + 12} ${baseline - 12} c 14 -26 30 -4 14 8`} fill="none" stroke={hex} strokeOpacity={0.25 + 0.75 * w} strokeWidth={1 + 9 * w} strokeLinecap="round" className="motion-safe:transition-all motion-safe:duration-500" />
          );
        }
        const lift = -Math.max(24, Math.abs(x2 - x1) * 0.45);
        const path = `M ${x1} ${baseline - 12} Q ${(x1 + x2) / 2} ${baseline - 12 + lift} ${x2} ${baseline - 12}`;
        return blocked ? (
          <path key={j} d={path} fill="none" stroke="#64748b" strokeOpacity={0.5} strokeWidth={1} strokeDasharray="3 4" />
        ) : (
          <path key={j} d={path} fill="none" stroke={hex} strokeOpacity={0.25 + 0.75 * w} strokeWidth={1 + 9 * w} strokeLinecap="round" className="motion-safe:transition-all motion-safe:duration-500" />
        );
      })}
      {tokens.map((token, i) => (
        <g key={token}>
          <rect x={x(i) - 20} y={baseline - 10} width={40} height={24} rx={7} fill={i === query ? "#3b82f6" : "#17243a"} stroke={allowed?.[i] === false ? "#f87171" : "#263449"} strokeDasharray={allowed?.[i] === false ? "3 3" : undefined} />
          <text x={x(i)} y={baseline + 7} textAnchor="middle" className="fill-fg font-mono text-[12px]">
            {token}
          </text>
          <text x={x(i)} y={baseline + 30} textAnchor="middle" className="fill-muted font-mono text-[11px]">
            {allowed?.[i] === false ? "✗" : percent(weights[i] ?? 0)}
          </text>
        </g>
      ))}
    </svg>
    </Scroll>
  );
}

/**
 * Signed contributions as diverging bars around a zero line: positive to the right, negative to the
 * left, each in its own colour, with the value written next to it. The scale is shared by all rows.
 */
export function ContributionBars({ rows, label }: { rows: readonly { label: string; value: number; hex: string; note?: string }[]; label: string }) {
  const top = Math.max(1e-9, ...rows.map((row) => Math.abs(row.value)));
  return (
    <ul className="flex flex-col gap-1.5" aria-label={label}>
      {rows.map((row) => {
        const share = Math.abs(row.value) / top;
        return (
          <li key={row.label} className="grid grid-cols-[minmax(4.5rem,auto)_1fr_3.5rem] items-center gap-2 font-mono text-xs">
            <span className="whitespace-nowrap text-muted">
              <MathText text={row.label} />
            </span>
            <span className="relative grid h-4 grid-cols-2 rounded bg-canvas" aria-hidden="true">
              <span className="relative">
                {row.value < 0 && <span className="absolute inset-y-0 right-0 rounded-l motion-safe:transition-all motion-safe:duration-500" style={{ width: `${share * 100}%`, backgroundColor: row.hex }} />}
              </span>
              <span className="relative border-l border-muted/60">
                {row.value > 0 && <span className="absolute inset-y-0 left-0 rounded-r motion-safe:transition-all motion-safe:duration-500" style={{ width: `${share * 100}%`, backgroundColor: row.hex }} />}
              </span>
            </span>
            <span className={`text-right ${row.value < 0 ? "text-slate-300" : "text-fg"}`}>{number(row.value)}</span>
          </li>
        );
      })}
    </ul>
  );
}

/** A labelled control row: controls wrap on narrow screens. */
export function Controls({ children }: { children: ReactNode }) {
  return <div className="flex flex-wrap items-start gap-x-6 gap-y-3">{children}</div>;
}

/** A pipeline rail: one button per stage, the current one pressed. Keyboard: Tab to a stage, Enter to open. */
export function StageRail<T extends string>({ stages, current, onSelect, label }: { stages: readonly { id: T; label: string; disabled?: boolean }[]; current: T; onSelect: (id: T) => void; label: string }) {
  return (
    <ol className="flex flex-wrap gap-1.5" aria-label={label}>
      {stages.map((stage, i) => {
        const active = stage.id === current;
        return (
          <li key={stage.id} className="flex items-center gap-1.5">
            {i > 0 && (
              <span aria-hidden="true" className="text-muted">
                →
              </span>
            )}
            <button
              type="button"
              aria-pressed={active}
              disabled={stage.disabled}
              onClick={() => onSelect(stage.id)}
              className={`rounded-lg border px-2.5 py-1 text-xs focus-visible:outline-2 focus-visible:outline-accent disabled:cursor-not-allowed disabled:opacity-40 ${
                active ? "border-accent bg-accent/20 text-fg" : "border-line text-muted hover:text-fg"
              }`}
            >
              <MathText text={stage.label} />
            </button>
          </li>
        );
      })}
    </ol>
  );
}

/** A tensor's numbers as a compact heat strip, for one row (a vector) in a head's colour. */
export function VectorStrip({ name, values, hex, digits = 2 }: { name: string; values: readonly number[]; hex: string; digits?: number }) {
  const top = Math.max(1e-9, ...values.map(Math.abs));
  return (
    <div className="flex shrink-0 flex-col gap-1">
      <span className="font-mono text-xs text-muted">
        <MathText text={name} /> [{values.length}]
      </span>
      <span className="flex gap-px" role="img" aria-label={`${name.replaceAll("_", " ")}: ${values.map((v) => number(v, digits)).join(", ")}`}>
        {values.map((v, i) => (
          <span key={i} className="flex h-8 min-w-10 items-center justify-center rounded-sm px-1 font-mono text-[11px] tabular-nums text-fg" style={{ backgroundColor: v < 0 ? `rgba(148,163,184,${(0.15 + 0.6 * Math.min(1, -v / top)).toFixed(3)})` : tint(hex, 0.12 + 0.6 * Math.min(1, v / top)) }}>
            {number(v, digits)}
          </span>
        ))}
      </span>
    </div>
  );
}

/** Preset buttons with the selected preset's description underneath; notation (d_k, W^O) is rendered. */
export function PresetPicker({ presets, current, onSelect }: { presets: readonly { id: string; label: string; description: string }[]; current: string | null; onSelect: (id: string) => void }) {
  const selected = presets.find((preset) => preset.id === current);
  return (
    <div className="flex flex-col gap-2">
      <div role="group" aria-label="Examples" className="flex flex-wrap gap-2">
        {presets.map((preset) => (
          <button key={preset.id} type="button" aria-pressed={preset.id === current} onClick={() => onSelect(preset.id)} className={pillClass(preset.id === current)}>
            <MathText text={preset.label} />
          </button>
        ))}
      </div>
      <p className="text-xs leading-5 text-muted">
        <MathText text={selected ? selected.description : "Edited values (not one of the examples)."} />
      </p>
    </div>
  );
}

/** One choice out of a few, as pressed/unpressed buttons, with notation rendered in the labels. */
export function OptionGroup<T extends string | number>({ label, options, value, onChange }: { label: string; options: readonly { value: T; label: string }[]; value: T; onChange: (value: T) => void }) {
  return (
    <div className="flex flex-col gap-1.5">
      <p className="text-xs font-medium text-muted">
        <MathText text={label} />
      </p>
      <div role="group" aria-label={label.replaceAll("_", " ")} className="flex flex-wrap gap-2">
        {options.map((option) => (
          <button key={String(option.value)} type="button" aria-pressed={option.value === value} onClick={() => onChange(option.value)} className={pillClass(option.value === value)}>
            <MathText text={option.label} />
          </button>
        ))}
      </div>
    </div>
  );
}
