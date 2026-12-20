"use client";

import { useMemo, type Dispatch } from "react";
import { ComputeError, ResetButton } from "@/components/experiments/self-attention/controls";
import { IntegerInput } from "@/components/experiments/positional-encoding/ui";
import { Badge, Panel } from "@/components/experiments/tokenization/Panel";
import { Insight, StatList } from "@/components/experiments/tokenization/lab-ui";
import { DIMENSION_STYLES, headStyle } from "@/components/multi-head/palette";
import { MathText } from "@/components/multi-head/ui";
import { formatBytes, OptionGroup, PresetPicker } from "./lab-ui";
import { BUILDABLE_HEADS, CONFIG_LIMITS, CONFIG_PRESETS, configView, elementCount, type ConfigAction, type ConfigField, type ConfigState, type ShapeRow } from "./config-state";

const count = (value: number) => value.toLocaleString("en-US");

/**
 * One tensor drawn as a rectangle whose width and height follow its last two axes on a shared
 * logarithmic scale (so 8 and 8,192 both fit), stacked h deep for per-head tensors.
 */
function ShapeGlyph({ row, scale }: { row: ShapeRow; scale: (size: number) => number }) {
  const width = scale(row.sizes.at(-1) ?? 1);
  const height = scale(row.sizes.at(-2) ?? 1);
  const perHead = row.axes.includes("h");
  const depth = perHead ? Math.min(6, row.sizes[row.axes.indexOf("h")] ?? 1) : 1;
  const hex = DIMENSION_STYLES[row.tone].hex;
  return (
    <span className="relative block shrink-0" style={{ width: width + (depth - 1) * 5, height: height + (depth - 1) * 5 }} aria-hidden="true">
      {Array.from({ length: depth }, (_, d) => (
        <span
          key={d}
          className="absolute rounded-[3px] border-[1.5px]"
          style={{
            left: (depth - 1 - d) * 5,
            top: d * 5,
            width,
            height,
            borderColor: perHead ? headStyle(depth - 1 - d).hex : hex,
            backgroundColor: `${perHead ? headStyle(depth - 1 - d).hex : hex}2e`,
          }}
        />
      ))}
    </span>
  );
}

function ShapeList({ rows }: { rows: readonly ShapeRow[] }) {
  const largest = Math.max(...rows.flatMap((row) => row.sizes.slice(-2)));
  // log scale: size 1 → 6 px, the largest axis → 96 px.
  const scale = (size: number) => 6 + (90 * Math.log2(size)) / Math.max(1, Math.log2(largest));
  return (
    <ol className="flex flex-col gap-2">
      {rows.map((row) => (
        <li key={row.id} className="grid grid-cols-[6.5rem_1fr] items-center gap-3 rounded-xl border border-line bg-canvas/40 px-3 py-2 sm:grid-cols-[7.5rem_1fr]">
          <span className="flex min-h-12 items-center justify-center">
            <ShapeGlyph row={row} scale={scale} />
          </span>
          <span className="flex min-w-0 flex-col gap-0.5">
            <span className="text-sm font-medium text-fg">
              <MathText text={row.name} />
            </span>
            <span className="flex flex-wrap gap-x-2 font-mono text-xs">
              <span className="whitespace-nowrap text-blue-300">
                [<MathText text={row.axes.join(" × ")} />]
              </span>
              <span className="whitespace-nowrap text-fg">= [{row.sizes.map(count).join(" × ")}]</span>
              <span className="whitespace-nowrap text-muted">{count(elementCount(row))} numbers</span>
            </span>
            <span className="text-xs leading-5 text-muted">
              <MathText text={row.note} />
            </span>
          </span>
        </li>
      ))}
    </ol>
  );
}

/** A horizontal stacked bar: each part's share of the total, labelled underneath. */
function StackedBar({ parts, label, format }: { parts: readonly { label: string; value: number; hex: string }[]; label: string; format: (value: number) => string }) {
  const total = parts.reduce((sum, part) => sum + part.value, 0);
  return (
    <div className="flex flex-col gap-2">
      <div className="flex h-5 overflow-hidden rounded-md bg-canvas" role="img" aria-label={`${label}: ${parts.map((p) => `${p.label} ${format(p.value)}`).join(", ")}`}>
        {parts.map((part) => (
          <span key={part.label} className="h-full motion-safe:transition-all motion-safe:duration-500" style={{ width: `${total > 0 ? (part.value / total) * 100 : 0}%`, backgroundColor: part.hex }} />
        ))}
      </div>
      <ul className="flex flex-wrap gap-x-5 gap-y-1 text-xs text-muted">
        {parts.map((part) => (
          <li key={part.label} className="flex items-center gap-1.5">
            <span aria-hidden="true" className="size-2.5 rounded-sm" style={{ backgroundColor: part.hex }} />
            <MathText text={part.label} />: <span className="font-mono text-fg">{format(part.value)}</span> ({total > 0 ? Math.round((part.value / total) * 100) : 0}%)
          </li>
        ))}
      </ul>
    </div>
  );
}

const FIELDS: readonly ConfigField[] = ["n", "batch", "dModel", "heads"];

/** Explorer 1: a configuration's every tensor shape, parameter count, multiplication count and memory, from lib/attention. */
export function ShapesExplorer({ state, dispatch }: { state: ConfigState; dispatch: Dispatch<ConfigAction> }) {
  const view = useMemo(() => configView(state), [state]);
  const field = (name: ConfigField) => (
    <IntegerInput key={name} label={CONFIG_LIMITS[name].label} value={state[name]} min={CONFIG_LIMITS[name].min} max={CONFIG_LIMITS[name].max} onChange={(value) => dispatch({ type: "setField", field: name, value })} />
  );

  return (
    <div className="flex flex-col gap-6">
      <Panel title="1. Configuration" headingId="mh-shapes-config" description={<MathText text="Choose the sizes. The library resolves d_k and d_v and counts everything without building any matrix, so full-size models work too." />}>
        <PresetPicker presets={CONFIG_PRESETS} current={state.preset} onSelect={(id) => dispatch({ type: "loadPreset", id })} />
        <div className="flex flex-wrap gap-4">{FIELDS.map(field)}</div>
        <OptionGroup
          label="Head widths"
          options={[
            { value: "standard", label: "Standard: d_k = d_v = d_model / h" },
            { value: "explicit", label: "Explicit d_k and d_v" },
          ]}
          value={state.mode}
          onChange={(mode) => dispatch({ type: "setMode", mode })}
        />
        {state.mode === "explicit" && <div className="flex flex-wrap gap-4">{(["dK", "dV"] as const).map(field)}</div>}
        <OptionGroup
          label="Bytes per stored number"
          options={[
            { value: 4, label: "4 (32-bit floats)" },
            { value: 2, label: "2 (16-bit floats)" },
          ]}
          value={state.bytesPerValue}
          onChange={(bytes) => dispatch({ type: "setBytes", bytes })}
        />
        <ResetButton onReset={() => dispatch({ type: "reset" })} />
      </Panel>

      {!view.ok ? (
        <ComputeError message={view.message} />
      ) : (
        <>
          <Panel
            title="2. Every tensor, in order"
            headingId="mh-shapes-list"
            aside={<Badge>B = batch</Badge>}
            description={<MathText text="Drawn on a shared logarithmic scale (width = last axis, height = the one before). Per-head tensors are stacked, one card per head (up to six drawn)." />}
          >
            <p className="text-sm text-muted">
              d_k = <span className="font-mono text-teal-300">{count(view.value.config.dK)}</span>, d_v = <span className="font-mono text-violet-300">{count(view.value.config.dV)}</span>
              {view.value.standardWidths ? " (= d_model / h: the total width h·d_v equals d_model)." : " (chosen explicitly: h·d_k and h·d_v differ from d_model, which is allowed)."}
            </p>
            <ShapeList rows={view.value.shapes} />
          </Panel>

          <Panel title="3. Parameters, multiplications and memory" headingId="mh-shapes-cost" description={<MathText text="Simplified counts from multiHeadParameterCount, multiHeadAttentionCost and multiHeadMemoryEstimate. Multiplications are for one sequence; memory is for the whole batch." />}>
            <StatList
              label="Totals"
              stats={[
                { label: "Parameters", value: count(view.value.parameters.total), hint: `${formatBytes(view.value.memory.parameterBytes)} stored` },
                { label: "Multiplications / sequence", value: count(view.value.cost.totalMultiplications) },
                { label: "Attention matrices", value: count(view.value.cost.attentionMatrixEntries), hint: "h · n² per sequence" },
                { label: "Activation memory", value: formatBytes(view.value.memory.activationBytes), hint: `batch of ${count(view.value.memory.batch)}` },
              ]}
            />
            <div className="flex flex-col gap-1">
              <p className="text-sm font-medium text-fg">Where the multiplications go</p>
              <StackedBar
                label="Multiplications per sequence"
                format={count}
                parts={[
                  { label: "Q, K, V projections", value: view.value.cost.projectionMultiplications, hex: DIMENSION_STYLES.dK.hex },
                  { label: "scores and A·V (n²)", value: view.value.cost.attentionMultiplications, hex: DIMENSION_STYLES.heads.hex },
                  { label: "Concat·W^O", value: view.value.cost.outputProjectionMultiplications, hex: DIMENSION_STYLES.dModel.hex },
                ]}
              />
            </div>
            <div className="flex flex-col gap-1">
              <p className="text-sm font-medium text-fg">What the activations hold</p>
              <StackedBar
                label="Activation memory"
                format={(v) => formatBytes(v * view.value.memory.bytesPerValue)}
                parts={[
                  { label: "Q, K, V", value: view.value.memory.projectionValues, hex: DIMENSION_STYLES.dK.hex },
                  { label: "attention weights (n²)", value: view.value.memory.attentionValues, hex: DIMENSION_STYLES.heads.hex },
                  { label: "concat and output", value: view.value.memory.outputValues, hex: DIMENSION_STYLES.dModel.hex },
                ]}
              />
            </div>
            <p className="text-xs leading-5 text-muted">
              Parameters: Wq, Wk, Wv {count(view.value.parameters.projectionWeights)} + W<sup>O</sup> {count(view.value.parameters.outputWeights)} + biases {count(view.value.parameters.biases)}. A decoder&rsquo;s key/value cache adds{" "}
              {count(view.value.memory.kvCacheValuesPerToken)} numbers per generated token and layer. These are simplified counts of stored numbers and multiplications, not measured speed or memory: real frameworks may keep extra
              tensors, free them early, or never build the n × n matrices.
            </p>
            {view.value.buildable.ok ? (
              <p className="text-xs text-emerald-300">✓ Small enough for this site&rsquo;s attention library to build every matrix in your browser.</p>
            ) : (
              <p className="text-xs text-amber-200">
                Counted, but too large for this site&rsquo;s educational library to build in a browser (at most {BUILDABLE_HEADS} heads, 512 positions and 1,024 columns): {view.value.buildable.reason}
              </p>
            )}
          </Panel>

          <Insight title="What changes with h, and what does not">
            With d_k = d_v = d_model / h, adding heads leaves the parameters and the projection work unchanged: the same d_model columns are only cut into more,
            narrower slices. What grows is the number of n × n attention matrices, h of them per sequence.
          </Insight>
        </>
      )}
    </div>
  );
}
