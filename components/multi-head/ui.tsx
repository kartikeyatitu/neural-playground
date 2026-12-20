"use client";

import { useEffect, useState, useSyncExternalStore, type ReactNode } from "react";
import type { TensorData } from "@/content/lessons/types";
import { formatCell, shapeLabel } from "@/components/attention/format";
import { DIMENSION_STYLES, headStyle, type DimensionName } from "./palette";

// ── Motion ────────────────────────────────────────────────────────────────────

const REDUCED_MOTION = "(prefers-reduced-motion: reduce)";

function subscribeReducedMotion(onChange: () => void): () => void {
  const query = window.matchMedia(REDUCED_MOTION);
  query.addEventListener("change", onChange);
  return () => query.removeEventListener("change", onChange);
}

/** True when the reader asked the system for reduced motion. False during server rendering. */
export function usePrefersReducedMotion(): boolean {
  return useSyncExternalStore(
    subscribeReducedMotion,
    () => window.matchMedia(REDUCED_MOTION).matches,
    () => false,
  );
}

export interface Player {
  step: number;
  total: number;
  playing: boolean;
  atEnd: boolean;
  toggle: () => void;
  next: () => void;
  previous: () => void;
  reset: () => void;
  goTo: (step: number) => void;
}

/**
 * Step-by-step playback for animated figures. Play advances one step per interval and stops on the
 * last step; Previous, Next and Reset work at any time. With reduced motion, the steps still advance
 * but the figures skip their transitions (they use Tailwind's motion-safe: variants), and playback
 * is slower so each state can be read.
 */
export function usePlayer(total: number, intervalMs = 1400): Player {
  const reduced = usePrefersReducedMotion();
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  const atEnd = step >= total - 1;
  const running = playing && !atEnd;

  useEffect(() => {
    if (!running) return;
    const id = window.setInterval(() => setStep((s) => Math.min(s + 1, total - 1)), reduced ? intervalMs * 1.5 : intervalMs);
    return () => window.clearInterval(id);
  }, [running, total, intervalMs, reduced]);

  return {
    step,
    total,
    playing: running,
    atEnd,
    toggle: () => {
      if (running) return setPlaying(false);
      if (atEnd) setStep(0);
      setPlaying(true);
    },
    next: () => {
      setPlaying(false);
      setStep((s) => Math.min(s + 1, total - 1));
    },
    previous: () => {
      setPlaying(false);
      setStep((s) => Math.max(s - 1, 0));
    },
    reset: () => {
      setPlaying(false);
      setStep(0);
    },
    goTo: (target: number) => {
      setPlaying(false);
      setStep(Math.min(Math.max(target, 0), total - 1));
    },
  };
}

// ── Controls ──────────────────────────────────────────────────────────────────

const buttonClass =
  "rounded-lg border border-line px-3 py-1.5 text-sm text-fg hover:bg-canvas disabled:cursor-not-allowed disabled:opacity-40 focus-visible:outline-2 focus-visible:outline-accent";

/** Play / pause, previous, next and reset, with the current step announced politely. */
export function PlayerControls({ player, label, stepLabel }: { player: Player; label: string; stepLabel: string }) {
  return (
    <div className="flex flex-wrap items-center gap-2" role="group" aria-label={`${label} playback`}>
      <button type="button" className={buttonClass} onClick={player.toggle} aria-pressed={player.playing}>
        {player.playing ? "❚❚ Pause" : player.atEnd ? "↻ Replay" : "▶ Play"}
      </button>
      <button type="button" className={buttonClass} onClick={player.previous} disabled={player.step === 0} aria-label="Previous step">
        ‹ Back
      </button>
      <button type="button" className={buttonClass} onClick={player.next} disabled={player.atEnd} aria-label="Next step">
        Step ›
      </button>
      <button type="button" className={buttonClass} onClick={player.reset} disabled={player.step === 0 && !player.playing}>
        Reset
      </button>
      <p className="text-sm text-muted" aria-live="polite">
        <span className="font-mono text-xs">
          {player.step + 1}/{player.total}
        </span>{" "}
        <MathText text={stepLabel} />
      </p>
    </div>
  );
}

export interface ToggleOption<T> {
  label: string;
  value: T;
  /** Optional colour swatch (a hex colour), e.g. for heads. */
  swatch?: string;
}

/** A row of mutually exclusive buttons (aria-pressed). Used for choosing a token, a head or a variant. */
export function ToggleGroup<T extends string | number>({
  label,
  options,
  value,
  onChange,
}: {
  label: string;
  options: readonly ToggleOption<T>[];
  value: T;
  onChange: (value: T) => void;
}) {
  return (
    <div className="flex flex-wrap items-center gap-2" role="group" aria-label={label}>
      <span className="text-xs text-muted"><MathText text={label} /></span>
      {options.map((option) => {
        const active = option.value === value;
        return (
          <button
            key={String(option.value)}
            type="button"
            aria-pressed={active}
            onClick={() => onChange(option.value)}
            className={`flex items-center gap-1.5 rounded-lg border px-2.5 py-1 font-mono text-xs focus-visible:outline-2 focus-visible:outline-accent ${
              active ? "border-accent bg-accent/20 text-fg" : "border-line text-muted hover:text-fg"
            }`}
          >
            {option.swatch && <span aria-hidden="true" className="size-2.5 rounded-full" style={{ backgroundColor: option.swatch }} />}
            <MathText text={option.label} />
          </button>
        );
      })}
    </div>
  );
}

/** "Head 1" with its colour swatch. */
export function HeadName({ head, className = "" }: { head: number; className?: string }) {
  const style = headStyle(head);
  return (
    <span className={`inline-flex items-center gap-1.5 font-medium ${style.text} ${className}`}>
      <span aria-hidden="true" className="size-2.5 rounded-full" style={{ backgroundColor: style.hex }} />
      {style.name}
    </span>
  );
}

/** A dimension written in its colour, e.g. d_k = 4. */
export function Dim({ name, value }: { name: DimensionName; value?: number }) {
  const style = DIMENSION_STYLES[name];
  return (
    <span className={`font-mono font-semibold ${style.text}`}>
      {style.label}
      {value !== undefined && <span className="font-normal"> = {value}</span>}
    </span>
  );
}

/** One axis of a shape: a dimension, or a product of dimensions such as h·d_v. */
export type Axis = DimensionName | readonly DimensionName[];

/** A shape like [n × h·d_v] with each dimension in its colour. */
export function Shape({ dims }: { dims: readonly Axis[] }) {
  return (
    <span className="whitespace-nowrap font-mono text-xs">
      [
      {dims.map((axis, i) => (
        <span key={i}>
          {i > 0 && " × "}
          {(typeof axis === "string" ? [axis] : axis).map((name, k) => (
            <span key={k}>
              {k > 0 && "·"}
              <span className={DIMENSION_STYLES[name].text}>
                <MathText text={DIMENSION_STYLES[name].label} />
              </span>
            </span>
          ))}
        </span>
      ))}
      ]
    </span>
  );
}

/** The dimension legend shown under shape figures. */
export function DimensionLegend({ names }: { names: readonly DimensionName[] }) {
  return (
    <ul className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted" aria-label="Dimension colours">
      {names.map((name) => (
        <li key={name} className="flex items-center gap-1.5">
          <span aria-hidden="true" className="size-2.5 rounded-sm" style={{ backgroundColor: DIMENSION_STYLES[name].hex }} />
          <span className={`font-mono ${DIMENSION_STYLES[name].text}`}>
            <MathText text={DIMENSION_STYLES[name].label} />
          </span>{" "}
          {DIMENSION_STYLES[name].meaning}
        </li>
      ))}
    </ul>
  );
}

/** A horizontally scrollable, keyboard-focusable region for wide content, so the page never overflows. */
export function Scroll({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div role="region" aria-label={label} tabIndex={0} className="relative -mx-1 overflow-x-auto px-1 pb-1 focus-visible:outline-2 focus-visible:outline-accent">
      {children}
    </div>
  );
}

// ── Tensors ───────────────────────────────────────────────────────────────────

interface GroupedTensorProps {
  tensor: TensorData;
  /** Columns per head: column c belongs to head ⌊c / groupWidth⌋ and is tinted in its colour. */
  groupWidth?: number;
  /** The first head's index, for a tensor that is one head's slice. */
  headOffset?: number;
  /** Colour class for the name, e.g. a role colour. */
  nameClass?: string;
  highlightRow?: number;
  highlightColumn?: number;
  /** A single cell to emphasise (overrides row/column highlights for that cell). */
  highlightCell?: readonly [number, number];
  /** With groupWidth: dim every column that does not belong to this head. */
  focusHead?: number;
  /** Leave out the row labels (for a slice drawn flush against the one before it). */
  hideRowLabels?: boolean;
}

/**
 * A small matrix with real table headers (so a screen reader announces “t₁, d2: 0.5”), its shape,
 * optional per-head column tints and highlights. Highlights use weight and outline, not colour alone.
 */
export function GroupedTensor({
  tensor,
  groupWidth,
  headOffset,
  nameClass = "text-fg",
  highlightRow,
  highlightColumn,
  highlightCell,
  focusHead,
  hideRowLabels = false,
}: GroupedTensorProps) {
  const digits = tensor.digits ?? 2;
  const headOf = (c: number) => (headOffset ?? 0) + (groupWidth ? Math.floor(c / groupWidth) : 0);
  // Tinted whenever the columns belong to heads: a packed matrix (groupWidth) or one head's slice (headOffset, including head 0).
  const tinted = groupWidth !== undefined || headOffset !== undefined;
  const isCell = (r: number, c: number) => highlightCell !== undefined && highlightCell[0] === r && highlightCell[1] === c;
  const isLit = (r: number, c: number) => isCell(r, c) || highlightRow === r || highlightColumn === c;
  const dimmed = (c: number) => focusHead !== undefined && headOf(c) !== focusHead;
  return (
    <div className="flex shrink-0 flex-col gap-1" data-tensor={tensor.name}>
      <p className="whitespace-nowrap font-mono text-sm">
        <span className={`font-semibold ${nameClass}`}>
          <MathText text={tensor.name} />
        </span>{" "}
        <span className="text-xs text-muted">{shapeLabel(tensor.values)}</span>
      </p>
      <table className="w-max border-collapse rounded-lg bg-canvas text-right font-mono text-xs">
        <caption className="sr-only">
          {tensor.name}, {tensor.values.length} rows by {tensor.values[0]?.length ?? 0} columns
        </caption>
        <thead>
          <tr>
            {!hideRowLabels && <td className="px-1 py-0.5" />}
            {tensor.columnLabels.map((label, c) => (
              <th
                key={c}
                scope="col"
                className={`px-1.5 py-0.5 text-[10px] font-normal text-muted ${highlightColumn === c ? "font-semibold text-fg" : ""} ${dimmed(c) ? "opacity-35" : ""}`}
                style={tinted ? { borderBottom: `2px solid ${headStyle(headOf(c)).hex}` } : undefined}
              >
                {label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {tensor.values.map((row, r) => (
            <tr key={r}>
              {hideRowLabels ? null : (
                <th scope="row" className={`px-1.5 py-0.5 text-left text-[10px] font-normal text-muted ${highlightRow === r ? "font-semibold text-fg" : ""}`}>
                  {tensor.rowLabels[r]}
                </th>
              )}
              {row.map((value, c) => (
                <td
                  key={c}
                  className={`px-1.5 py-0.5 tabular-nums ${isLit(r, c) ? "font-semibold text-fg" : "text-muted"} ${isCell(r, c) ? "outline-2 -outline-offset-2 outline-fg" : ""} ${dimmed(c) ? "opacity-35" : ""} motion-safe:transition-opacity`}
                  style={tinted ? { backgroundColor: `${headStyle(headOf(c)).hex}${isLit(r, c) ? "40" : "14"}` } : isLit(r, c) ? { backgroundColor: "rgba(59,130,246,0.25)" } : undefined}
                >
                  {formatCell(value, digits)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** A weight heatmap (rows = queries, columns = keys) in a head's colour, every cell labelled with its value. */
export function WeightGrid({
  label,
  tokens,
  weights,
  hex,
  selectedRow,
  allowed,
  fullyMasked,
}: {
  label: string;
  tokens: readonly string[];
  weights: readonly (readonly number[])[];
  hex: string;
  selectedRow?: number;
  allowed?: readonly (readonly boolean[])[];
  /** Rows whose query may attend to no key: labelled “no valid key” and drawn hatched. */
  fullyMasked?: readonly boolean[];
}) {
  return (
    <table className="border-collapse text-center font-mono text-xs">
      <caption className="sr-only">{label}: rows are queries, columns are keys</caption>
      <thead>
        <tr>
          <td className="px-1 text-left font-sans text-[10px] text-muted">q ↓ k →</td>
          {tokens.map((token) => (
            <th key={token} scope="col" className="min-w-11 px-1 py-0.5 text-[10px] font-normal text-muted">
              {token}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {weights.map((row, i) => (
          <tr key={i} className={selectedRow === i ? "outline-2 -outline-offset-1 outline-fg" : ""} style={fullyMasked?.[i] ? HATCH : undefined}>
            <th scope="row" className={`whitespace-nowrap px-1.5 text-left text-[10px] ${selectedRow === i ? "font-semibold text-fg" : "font-normal text-muted"}`}>
              {tokens[i]}
              {fullyMasked?.[i] && <span className="ml-1 rounded bg-red-400/20 px-1 font-sans text-[9px] text-red-300">no valid key</span>}
            </th>
            {row.map((w, j) => {
              const blocked = allowed !== undefined && allowed[i]?.[j] === false;
              return (
                <td key={j} className={`h-9 px-1 tabular-nums ${!blocked && w > 0.5 ? "font-semibold text-canvas" : "text-fg"}`} style={{ backgroundColor: blocked ? "transparent" : `${hex}${Math.round((0.08 + 0.8 * w) * 255).toString(16).padStart(2, "0")}` }}>
                  {blocked ? (
                    <span className="text-muted">
                      ✗<span className="sr-only"> blocked</span>
                    </span>
                  ) : (
                    formatCell(w, 2)
                  )}
                </td>
              );
            })}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

const HATCH = { backgroundImage: "repeating-linear-gradient(135deg, rgba(248,113,113,0.12) 0 4px, transparent 4px 8px)" } as const;

// ── Mathematical text ─────────────────────────────────────────────────────────

/**
 * Renders lesson notation: `_x` as a subscript and `^x` as a superscript after a letter, digit or
 * bracket (Q_i, d_model, W^O, K_i^T), and `backtick spans` as code, left exactly as written.
 */
export function MathText({ text }: { text: string }) {
  const parts: ReactNode[] = [];
  let key = 0;
  for (const chunk of text.split(/(`[^`]+`)/)) {
    if (chunk.length > 1 && chunk.startsWith("`") && chunk.endsWith("`")) {
      parts.push(
        <code key={key++} className="rounded bg-canvas px-1 font-mono text-[0.9em] text-blue-300">
          {chunk.slice(1, -1)}
        </code>,
      );
      continue;
    }
    const pattern = /(?<=[A-Za-z0-9)\]'])([_^])([A-Za-z0-9]+)/g;
    let last = 0;
    for (const match of chunk.matchAll(pattern)) {
      parts.push(chunk.slice(last, match.index));
      const content = match[2] ?? "";
      parts.push(match[1] === "_" ? <sub key={key++}>{content}</sub> : <sup key={key++}>{content}</sup>);
      last = match.index + match[0].length;
    }
    parts.push(chunk.slice(last));
  }
  return <>{parts}</>;
}

/** The card every Multi-Head figure sits in (as components/attention/Figure), with notation rendered by MathText. */
export function MhFigure({ caption, note, children }: { caption: string; note?: string; children: ReactNode }) {
  return (
    <figure className="flex min-w-0 flex-col gap-4 rounded-2xl bg-surface p-4 sm:p-6">
      <figcaption className="font-medium text-fg">
        <MathText text={caption} />
      </figcaption>
      {children}
      {note && (
        <p className="border-t border-line pt-3 text-xs leading-5 text-muted">
          <MathText text={note} />
        </p>
      )}
    </figure>
  );
}

/**
 * A tensor drawn as a small grid of squares, darker for larger magnitudes (negative values in grey),
 * labelled with its name and shape. Every value is in the accessible name and in each cell's tooltip.
 */
export function MiniMatrix({
  name,
  values,
  hex,
  cell = 10,
  max,
  className = "",
  showLabel = true,
}: {
  name: string;
  values: readonly (readonly number[])[];
  hex: string;
  cell?: number;
  /** The magnitude drawn at full colour; default: the largest magnitude in the matrix. */
  max?: number;
  className?: string;
  /** Hide the name-and-shape label (e.g. when several blocks share one label). */
  showLabel?: boolean;
}) {
  const top = max ?? Math.max(1e-9, ...values.flat().map(Math.abs));
  const rows = values.length;
  const columns = values[0]?.length ?? 0;
  return (
    <span className={`inline-flex shrink-0 flex-col items-center gap-0.5 ${className}`}>
      <span
        role="img"
        aria-label={`${name}, ${rows} by ${columns}: ${values.map((row) => row.map((v) => formatCell(v, 2)).join(", ")).join("; ")}`}
        className="grid gap-px rounded-sm bg-canvas p-px"
        style={{ gridTemplateColumns: `repeat(${columns}, ${cell}px)` }}
      >
        {values.flatMap((row, r) =>
          row.map((v, c) => (
            <span
              key={`${r}-${c}`}
              title={`${name}[${r}][${c}] = ${formatCell(v, 3)}`}
              style={{ width: cell, height: cell, backgroundColor: v < 0 ? `rgba(148,163,184,${(0.15 + 0.75 * Math.min(1, -v / top)).toFixed(3)})` : `${hex}${Math.round((0.1 + 0.85 * Math.min(1, v / top)) * 255).toString(16).padStart(2, "0")}` }}
            />
          )),
        )}
      </span>
      {showLabel && (
        <span className="whitespace-nowrap font-mono text-[10px] leading-tight text-muted">
          <MathText text={name} /> {rows}×{columns}
        </span>
      )}
    </span>
  );
}
