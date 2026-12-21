"use client";

import { useState } from "react";
import { tokenColorClasses, UNKNOWN_TOKEN_CLASSES } from "@/components/experiments/tokenization/token-colors";
import { MathText, MhFigure, PlayerControls, ToggleGroup, usePlayer } from "@/components/multi-head/ui";
import { showWhitespace, spokenText } from "@/lib/tokenization/unicode";
import type { BpeFigureStep, FigureToken, TokenizationFigure } from "@/content/tokenization/figure-types";

/**
 * The Module 01 lesson figures. They draw data computed in content/tokenization/lesson-figures.ts
 * and compute nothing beyond layout. Token chips use the Experiment's colour cycle, so a token looks
 * the same in Learn and Experiment; meaning never relies on colour alone (special tokens are
 * dotted and labelled, unknown tokens dashed, new symbols marked with “new”).
 */

const SPECIAL_CLASSES = "border-dotted border-slate-300/70 bg-slate-400/10 text-slate-200";

function describe(token: FigureToken): string {
  const kind = token.special ? "special token " : token.unknown ? "unknown token " : "";
  return `${kind}${spokenText(token.text) || "space"}${token.id !== undefined ? `, ID ${token.id}` : ""}${token.fresh ? ", new" : ""}`;
}

/** One token: its text with whitespace made visible, and its ID underneath when known. */
function Chip({ token, index, showId = true }: { token: FigureToken; index: number; showId?: boolean }) {
  const look = token.special ? SPECIAL_CLASSES : token.unknown ? UNKNOWN_TOKEN_CLASSES : tokenColorClasses(index);
  return (
    <li className="flex flex-col items-center gap-0.5">
      <span aria-hidden="true" className={`rounded-md border px-1.5 py-0.5 font-mono text-sm whitespace-pre ${look} ${token.fresh ? "ring-2 ring-fg ring-offset-1 ring-offset-surface" : ""}`}>
        {showWhitespace(token.text)}
      </span>
      {showId && token.id !== undefined && (
        <span aria-hidden="true" className="font-mono text-[10px] text-muted tabular-nums">
          {token.id}
        </span>
      )}
      {token.fresh && <span aria-hidden="true" className="font-mono text-[10px] text-fg">new</span>}
      <span className="sr-only">{describe(token)}</span>
    </li>
  );
}

function ChipRow({ tokens, label, showIds = true }: { tokens: readonly FigureToken[]; label: string; showIds?: boolean }) {
  return (
    <ul className="flex flex-wrap gap-1.5" aria-label={label}>
      {tokens.map((token, i) => (
        <Chip key={i} token={token} index={i} showId={showIds} />
      ))}
    </ul>
  );
}

function Legend({ items }: { items: readonly { sample: string; className: string; label: string }[] }) {
  return (
    <ul className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted" aria-label="Legend">
      {items.map((item) => (
        <li key={item.label} className="flex items-center gap-1.5">
          <span aria-hidden="true" className={`rounded border px-1 font-mono text-[10px] ${item.className}`}>
            {item.sample}
          </span>
          {item.label}
        </li>
      ))}
    </ul>
  );
}

// ── Granularity ─────────────────────────────────────────────────────────────────

function Granularity({ figure }: { figure: Extract<TokenizationFigure, { kind: "granularity" }> }) {
  const [index, setIndex] = useState(0);
  const variant = figure.variants[index] ?? figure.variants[0];
  const longest = Math.max(...figure.variants.map((v) => v.tokens.length), 1);
  if (!variant) return null;
  const unknown = variant.tokens.filter((t) => t.unknown).length;
  return (
    <MhFigure caption={figure.caption} {...(figure.note ? { note: figure.note } : {})}>
      <p className="font-mono text-sm text-fg">“{figure.text}”</p>
      <ToggleGroup label="Split by" options={figure.variants.map((v, i) => ({ label: v.label, value: i }))} value={index} onChange={setIndex} />
      <ChipRow tokens={variant.tokens} label={`${variant.label} tokens`} />
      <p className="text-sm text-muted" aria-live="polite">
        <span className="text-fg">{variant.tokens.length} tokens</span> · vocabulary of {variant.vocabularySize} entries
        {unknown > 0 && <span className="text-amber-200"> · {unknown} unknown</span>}. <MathText text={variant.note} />
      </p>
      <table className="w-full max-w-md text-xs">
        <caption className="sr-only">Token count for each way of splitting</caption>
        <tbody>
          {figure.variants.map((v, i) => (
            <tr key={v.label} className={i === index ? "text-fg" : "text-muted"}>
              <th scope="row" className="w-40 py-0.5 pr-2 text-left font-normal">
                {v.label}
              </th>
              <td className="py-0.5">
                <span aria-hidden="true" className={`block h-2.5 rounded-sm ${i === index ? "bg-accent" : "bg-line"}`} style={{ width: `${(v.tokens.length / longest) * 100}%` }} />
              </td>
              <td className="w-16 py-0.5 pl-2 text-right font-mono tabular-nums">{v.tokens.length}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <Legend
        items={[
          { sample: "␣", className: tokenColorClasses(0), label: "a space kept inside a token" },
          { sample: "[UNK]", className: UNKNOWN_TOKEN_CLASSES, label: "dashed: unknown token" },
        ]}
      />
    </MhFigure>
  );
}

// ── BPE training ────────────────────────────────────────────────────────────────

function PairTable({ step }: { step: BpeFigureStep }) {
  const top = Math.max(...step.pairs.map((p) => p.count), 1);
  return (
    <table className="w-full text-xs">
      <caption className="pb-1 text-left text-muted">Pair counts {step.pairs.some((p) => p.chosen) ? "before this merge" : "at the start"}</caption>
      <thead className="sr-only">
        <tr>
          <th>Pair</th>
          <th>Count</th>
        </tr>
      </thead>
      <tbody>
        {step.pairs.map((p) => (
          <tr key={`${p.left}|${p.right}`} className={p.chosen ? "text-fg" : "text-muted"}>
            <th scope="row" className="w-20 py-0.5 pr-2 text-left font-mono font-normal whitespace-pre">
              {p.left} + {p.right}
            </th>
            <td className="py-0.5">
              <span aria-hidden="true" className={`block h-2.5 rounded-sm motion-safe:transition-all motion-safe:duration-500 ${p.chosen ? "bg-accent" : "bg-line"}`} style={{ width: `${(p.count / top) * 100}%` }} />
            </td>
            <td className="w-24 py-0.5 pl-2 text-right font-mono tabular-nums">
              {p.count}
              {p.chosen && <span className="ml-1 text-accent">← merge</span>}
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function BpeTraining({ figure }: { figure: Extract<TokenizationFigure, { kind: "bpeTraining" }> }) {
  const player = usePlayer(figure.steps.length, 2200);
  const step = figure.steps[player.step] ?? figure.steps[0];
  if (!step) return null;
  return (
    <MhFigure caption={figure.caption} {...(figure.note ? { note: figure.note } : {})}>
      <PlayerControls player={player} label="BPE training" stepLabel={step.label} />
      <div className="grid gap-5 md:grid-cols-2">
        <div className="flex flex-col gap-2">
          <p className="text-xs text-muted">Corpus (word × count)</p>
          <ul className="flex flex-col gap-1.5" aria-label="Corpus after this step">
            {step.words.map((word, w) => (
              <li key={w} className="flex items-center gap-2">
                <ul className="flex gap-1" aria-label={`Word ${w + 1}, count ${word.count}`}>
                  {word.symbols.map((symbol, i) => (
                    <Chip key={i} token={symbol} index={i} />
                  ))}
                </ul>
                <span className="font-mono text-xs text-muted">×{word.count}</span>
              </li>
            ))}
          </ul>
        </div>
        <PairTable step={step} />
      </div>
      <div className="flex flex-col gap-1.5">
        <p className="text-xs text-muted">Vocabulary ({step.vocabulary.length} entries)</p>
        <ChipRow tokens={step.vocabulary} label="Vocabulary" showIds={false} />
      </div>
      <p className="text-sm text-muted">
        <MathText text={step.note} />
      </p>
    </MhFigure>
  );
}

// ── Vocabulary size ─────────────────────────────────────────────────────────────

function VocabularySize({ figure }: { figure: Extract<TokenizationFigure, { kind: "vocabularySize" }> }) {
  const [index, setIndex] = useState(figure.points.length - 1);
  const point = figure.points[index] ?? figure.points[0];
  const longest = Math.max(...figure.points.map((p) => p.tokens.length), 1);
  if (!point) return null;
  return (
    <MhFigure caption={figure.caption} {...(figure.note ? { note: figure.note } : {})}>
      <p className="font-mono text-sm text-fg">“{figure.text}”</p>
      <ToggleGroup label="Merges learned" options={figure.points.map((p, i) => ({ label: String(p.merges), value: i }))} value={index} onChange={setIndex} />
      <ChipRow tokens={point.tokens} label={`Tokens after ${point.merges} merges`} />
      <p className="text-sm text-muted" aria-live="polite">
        <span className="text-fg">{point.tokens.length} tokens</span> with a vocabulary of {point.vocabularySize} entries.
      </p>
      <table className="w-full max-w-lg text-xs">
        <caption className="pb-1 text-left text-muted">Vocabulary size against sequence length</caption>
        <thead>
          <tr className="text-muted">
            <th scope="col" className="text-left font-normal">Merges</th>
            <th scope="col" className="text-left font-normal">Vocabulary</th>
            <th scope="col" className="font-normal">
              <span className="sr-only">Bar</span>
            </th>
            <th scope="col" className="text-right font-normal">Tokens</th>
          </tr>
        </thead>
        <tbody>
          {figure.points.map((p, i) => (
            <tr key={p.merges} className={i === index ? "text-fg" : "text-muted"}>
              <td className="w-16 py-0.5 font-mono tabular-nums">{p.merges}</td>
              <td className="w-20 py-0.5 font-mono tabular-nums">{p.vocabularySize}</td>
              <td className="py-0.5">
                <span aria-hidden="true" className={`block h-2.5 rounded-sm motion-safe:transition-all motion-safe:duration-500 ${i === index ? "bg-accent" : "bg-line"}`} style={{ width: `${(p.tokens.length / longest) * 100}%` }} />
              </td>
              <td className="w-12 py-0.5 text-right font-mono tabular-nums">{p.tokens.length}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </MhFigure>
  );
}

// ── Characters versus bytes ─────────────────────────────────────────────────────

const ROLE = {
  ascii: { mark: "A", label: "A: one-byte (ASCII) character", className: "border-sky-400/50 bg-sky-400/10 text-sky-200" },
  lead: { mark: "L", label: "L: lead byte, starts a multi-byte character", className: "border-violet-400/50 bg-violet-400/10 text-violet-200" },
  continuation: { mark: "C", label: "C: continuation byte", className: "border-dashed border-violet-300/50 bg-transparent text-violet-200" },
} as const;

function Bytes({ figure }: { figure: Extract<TokenizationFigure, { kind: "bytes" }> }) {
  const total = figure.characters.reduce((sum, c) => sum + c.bytes.length, 0);
  return (
    <MhFigure caption={figure.caption} {...(figure.note ? { note: figure.note } : {})}>
      <p className="text-sm text-muted">
        “<span className="font-mono text-fg">{figure.text}</span>”: <span className="text-fg">{figure.characters.length} characters</span>, <span className="text-fg">{total} bytes</span>
      </p>
      <ul className="flex flex-wrap gap-3" aria-label="Each character and its UTF-8 bytes">
        {figure.characters.map((c, i) => (
          <li key={i} className="flex flex-col items-center gap-1 rounded-lg border border-line px-2 py-1.5">
            <span className="font-mono text-lg text-fg" aria-hidden="true">
              {showWhitespace(c.char)}
            </span>
            <span className="font-mono text-[10px] text-muted">{c.codePoint}</span>
            <span className="flex gap-1" aria-hidden="true">
              {c.bytes.map((b, j) => (
                <span key={j} className={`flex flex-col items-center rounded border px-1 font-mono text-[11px] ${ROLE[b.role].className}`}>
                  {b.hex}
                  <span className="text-[9px] opacity-80">{ROLE[b.role].mark}</span>
                </span>
              ))}
            </span>
            <span className="sr-only">
              {spokenText(c.char) || "space"}, {c.codePoint}: {c.bytes.length} byte{c.bytes.length === 1 ? "" : "s"}, {c.bytes.map((b) => `${b.hex} ${b.role}`).join(", ")}
            </span>
          </li>
        ))}
      </ul>
      <Legend items={Object.values(ROLE).map((r) => ({ sample: r.mark, className: r.className, label: r.label }))} />
    </MhFigure>
  );
}

// ── WordPiece ───────────────────────────────────────────────────────────────────

function WordPiece({ figure }: { figure: Extract<TokenizationFigure, { kind: "wordpiece" }> }) {
  const player = usePlayer(figure.attempts.length, 1200);
  const attempt = figure.attempts[player.step] ?? figure.attempts[0];
  if (!attempt) return null;
  const characters = Array.from(figure.word);
  const verdict = attempt.found ? "in the vocabulary: keep it" : "not in the vocabulary: drop the last character";
  return (
    <MhFigure caption={figure.caption} {...(figure.note ? { note: figure.note } : {})}>
      <PlayerControls player={player} label="WordPiece" stepLabel={`try \`${attempt.candidate}\` — ${verdict}`} />
      <ol className="flex flex-wrap gap-0.5 font-mono text-base" aria-label={`The word ${figure.word}, one character per box`}>
        {characters.map((ch, i) => {
          const done = i < attempt.start;
          const inWindow = i >= attempt.start && i < attempt.end;
          return (
            <li
              key={i}
              className={`flex w-7 flex-col items-center rounded border py-0.5 ${inWindow ? (attempt.found ? "border-emerald-400 bg-emerald-400/15 text-fg" : "border-amber-300 border-dashed text-fg") : done ? "border-line bg-canvas text-muted" : "border-line text-muted"}`}
            >
              <span>{ch}</span>
              <span className="sr-only">{done ? "already covered" : inWindow ? "being tried" : "not yet covered"}</span>
            </li>
          );
        })}
      </ol>
      <p className="text-sm" aria-live="polite">
        <span className="font-mono text-fg">{attempt.candidate}</span>{" "}
        <span className={attempt.found ? "text-emerald-300" : "text-amber-200"}>{attempt.found ? "✓ found" : "✗ not found"}</span>
      </p>
      <div className="flex flex-col gap-1">
        <p className="text-xs text-muted">Pieces so far</p>
        {attempt.pieces.length > 0 ? <ChipRow tokens={attempt.pieces.map((text) => ({ text }))} label="Pieces so far" showIds={false} /> : <p className="text-sm text-muted">none yet</p>}
      </div>
    </MhFigure>
  );
}

// ── Padding and the attention mask ──────────────────────────────────────────────

const HATCH = "bg-[repeating-linear-gradient(45deg,transparent_0_4px,rgba(148,163,184,0.18)_4px_8px)]";

function Padding({ figure }: { figure: Extract<TokenizationFigure, { kind: "padding" }> }) {
  return (
    <MhFigure caption={figure.caption} {...(figure.note ? { note: figure.note } : {})}>
      <div className="flex flex-col gap-3">
        {figure.rows.map((row, r) => (
          <div key={r} className="flex flex-col gap-1">
            <p className="text-xs text-muted">
              Row {r + 1}: <span className="font-mono text-fg">“{row.text}”</span>
            </p>
            <ol className="flex flex-wrap gap-1.5" aria-label={`Row ${r + 1}: tokens, IDs and attention mask`}>
              {row.tokens.map((token, i) => {
                const masked = row.mask[i] === 0;
                return (
                  <li key={i} className="flex flex-col items-center gap-1">
                    <span aria-hidden="true" className={`flex min-w-12 flex-col items-center gap-0.5 rounded-md border px-1 py-1 font-mono text-xs ${token.special ? SPECIAL_CLASSES : tokenColorClasses(i)} ${masked ? HATCH : ""}`}>
                      <span className="whitespace-pre">{showWhitespace(token.text)}</span>
                      <span className="text-[10px] text-muted">{token.id}</span>
                    </span>
                    <span aria-hidden="true" className={`font-mono text-xs ${masked ? "text-muted" : "text-fg"}`}>
                      {row.mask[i]}
                    </span>
                    <span className="sr-only">
                      {describe(token)}, mask {row.mask[i]}
                    </span>
                  </li>
                );
              })}
            </ol>
          </div>
        ))}
      </div>
      <Legend
        items={[
          { sample: "[CLS]", className: SPECIAL_CLASSES, label: "dotted: special token added by the tokenizer" },
          { sample: "[PAD]", className: `${SPECIAL_CLASSES} ${HATCH}`, label: "hatched: padding, mask 0" },
          { sample: "1", className: "border-line text-fg", label: "number under each token: mask (1 = attend, 0 = ignore)" },
        ]}
      />
    </MhFigure>
  );
}

export function TokenizationFigureSwitch({ figure }: { figure: TokenizationFigure }) {
  switch (figure.kind) {
    case "granularity":
      return <Granularity figure={figure} />;
    case "bpeTraining":
      return <BpeTraining figure={figure} />;
    case "vocabularySize":
      return <VocabularySize figure={figure} />;
    case "bytes":
      return <Bytes figure={figure} />;
    case "wordpiece":
      return <WordPiece figure={figure} />;
    case "padding":
      return <Padding figure={figure} />;
  }
}
