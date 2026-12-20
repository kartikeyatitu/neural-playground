"use client";

import { useState } from "react";
import type { TensorData } from "@/content/lessons/types";
import { headStyle } from "../palette";
import { GroupedTensor, HeadName, MathText, MhFigure, PlayerControls, Scroll, ToggleGroup, usePlayer } from "../ui";

const optional = (note?: string) => (note ? { note } : {});
const headOptions = (count: number) => Array.from({ length: count }, (_, h) => ({ label: headStyle(h).name, value: h, swatch: headStyle(h).hex }));

/** Space between head blocks when they stand apart. */
const APART_PX = 28;
/** Each block's frame: a 2 px border and 4 px padding on both sides. */
const FRAME_PX = 12;

// ── A packed weight matrix ────────────────────────────────────────────────────

export function PackedWeightsFigure({ caption, weight, heads, outputName, note }: { caption: string; weight: TensorData; heads: number; outputName: string; note?: string }) {
  const [focus, setFocus] = useState<"all" | number>("all");
  const groupWidth = (weight.values[0]?.length ?? heads) / heads;
  return (
    <MhFigure caption={caption} {...optional(note)}>
      <ToggleGroup<"all" | number> label="Show columns of" options={[{ label: "every head", value: "all" }, ...headOptions(heads)]} value={focus} onChange={setFocus} />
      <Scroll label={`${weight.name}, columns grouped by head`}>
        <GroupedTensor tensor={weight} groupWidth={groupWidth} {...(focus === "all" ? {} : { focusHead: focus })} />
      </Scroll>
      <p className="text-xs text-muted" aria-live="polite">
        {focus === "all" ? (
          <>
            Each coloured block of {groupWidth} columns belongs to one head. One product X·{weight.name} computes every head&rsquo;s {outputName} at once.
          </>
        ) : (
          <>
            Only <HeadName head={focus} />
            &rsquo;s {groupWidth} columns (columns {focus * groupWidth}–{(focus + 1) * groupWidth - 1}) produce its <MathText text={`${outputName}_${focus + 1}`} />. The other
            columns belong to other heads.
          </>
        )}
      </p>
    </MhFigure>
  );
}

/**
 * Head blocks that slide: block h is drawn at its own place in a row with fixed gaps, and is
 * translated left by h × (gap + frame) while `together` is true, so the tables touch and read as one matrix.
 * A CSS transform moves the block without changing the layout, so nothing around it reflows.
 */
export function SlidingBlocks({ parts, together, framed, showCut }: { parts: readonly TensorData[]; together: boolean; framed: boolean; showCut: boolean }) {
  return (
    <div className="flex items-start" style={{ gap: APART_PX }}>
      {parts.map((part, h) => (
        <div
          key={h}
          className="relative flex shrink-0 flex-col gap-1 motion-safe:transition-transform motion-safe:duration-700"
          style={{ transform: together ? `translateX(${-h * (APART_PX + FRAME_PX)}px)` : "translateX(0)" }}
        >
          {showCut && h > 0 && <span aria-hidden="true" className="absolute top-0 -left-px h-full border-l-2 border-dashed border-red-400" />}
          <div className={`rounded-lg border-2 p-1 ${framed ? `border-dashed ${headStyle(h).border}` : "border-transparent"}`}>
            <GroupedTensor tensor={part} headOffset={h} nameClass={headStyle(h).text} hideRowLabels={h > 0} />
          </div>
          <HeadName head={h} className="text-xs" />
        </div>
      ))}
    </div>
  );
}

// ── Packed → heads (animated) ─────────────────────────────────────────────────

const SPLIT_STAGES = [
  "One packed matrix: every head's columns side by side.",
  "Mark the cuts between head blocks: every row is cut at the same columns.",
  "Slide the blocks apart: one matrix per head. No value was added, multiplied or changed.",
] as const;

export function SplitFigure({ caption, packed, parts, note }: { caption: string; packed: TensorData; parts: readonly TensorData[]; note?: string }) {
  const player = usePlayer(SPLIT_STAGES.length);
  const apart = player.step >= 2;
  return (
    <MhFigure caption={caption} {...optional(note)}>
      <PlayerControls player={player} label="Split into heads" stepLabel={SPLIT_STAGES[player.step] ?? ""} />
      <Scroll label="The packed matrix and its head slices">
        <div className="flex flex-col gap-2 pb-1">
          <p className="font-mono text-sm">
            <span className="font-semibold text-fg">
              <MathText text={apart ? parts.map((p) => p.name).join(", ") : packed.name} />
            </span>{" "}
            <span className="text-xs text-muted">
              {apart ? `${parts.length} × [${packed.values.length} × ${parts[0]?.values[0]?.length ?? 0}]` : `[${packed.values.length} × ${packed.values[0]?.length ?? 0}]`}
            </span>
          </p>
          <SlidingBlocks parts={parts} together={!apart} framed={apart} showCut={player.step === 1} />
        </div>
      </Scroll>
      <p className="text-xs text-muted">Rearranging only: every number keeps its value, its token row and its head colour.</p>
    </MhFigure>
  );
}

// ── One head's attention, step by step ────────────────────────────────────────

export function HeadPipelineFigure({
  caption,
  heads,
  note,
}: {
  caption: string;
  heads: readonly { stages: readonly { label: string; detail: string; tensor: TensorData }[] }[];
  note?: string;
}) {
  const [head, setHead] = useState(0);
  const stages = heads[head]?.stages ?? [];
  const player = usePlayer(stages.length);
  const stage = stages[player.step];
  return (
    <MhFigure caption={caption} {...optional(note)}>
      <ToggleGroup
        label="Head"
        options={headOptions(heads.length)}
        value={head}
        onChange={(value) => {
          setHead(value);
          player.reset();
        }}
      />
      <PlayerControls player={player} label={`${headStyle(head).name} attention`} stepLabel={stage ? `${stage.label}: ${stage.detail}` : ""} />
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        {stages.map((s, i) => (
          <div
            key={s.label}
            className={`flex min-w-0 flex-col gap-1 rounded-xl p-2 motion-safe:transition-opacity motion-safe:duration-500 ${i === player.step ? "bg-canvas ring-2 ring-fg" : ""} ${i > player.step ? "opacity-30" : "opacity-100"}`}
          >
            <span className="text-[11px] text-muted">
              {i + 1}. <MathText text={s.label} />
            </span>
            <Scroll label={s.tensor.name}>
              <GroupedTensor tensor={s.tensor} nameClass={headStyle(head).text} />
            </Scroll>
          </div>
        ))}
      </div>
    </MhFigure>
  );
}

// ── Heads → concatenation (animated) ──────────────────────────────────────────

const CONCAT_STAGES = [
  "Each head has produced its own output, [n × d_v].",
  "Slide the outputs together, row by row: token i's row from head 1, then from head 2.",
  "Concat(head_1, head_2): one matrix [n × h·d_v]. Still unmixed: each column comes from exactly one head.",
] as const;

export function ConcatFigure({ caption, parts, result, note }: { caption: string; parts: readonly TensorData[]; result: TensorData; note?: string }) {
  const player = usePlayer(CONCAT_STAGES.length);
  const together = player.step >= 1;
  return (
    <MhFigure caption={caption} {...optional(note)}>
      <PlayerControls player={player} label="Concatenate heads" stepLabel={CONCAT_STAGES[player.step] ?? ""} />
      <Scroll label="Head outputs and their concatenation">
        <div className="flex flex-col gap-2 pb-1">
          <p className="font-mono text-sm">
            <span className="font-semibold text-fg">{player.step === 2 ? result.name : parts.map((p) => p.name).join(", ")}</span>{" "}
            <span className="text-xs text-muted">
              {player.step === 2
                ? `[${result.values.length} × ${result.values[0]?.length ?? 0}]`
                : `${parts.length} × [${parts[0]?.values.length ?? 0} × ${parts[0]?.values[0]?.length ?? 0}]`}
            </span>
          </p>
          <SlidingBlocks parts={parts} together={together} framed={!together} showCut={false} />
        </div>
      </Scroll>
      <p className="text-xs text-muted">Rearranging only: no arithmetic happens here. Mixing the heads is the job of W<sup>O</sup>, next.</p>
    </MhFigure>
  );
}
