import { useId, useMemo, type Dispatch } from "react";
import { DataTable } from "@/components/learn/lesson/DataTable";
import { Badge, Panel } from "@/components/experiments/tokenization/Panel";
import { Insight, StatList } from "@/components/experiments/tokenization/lab-ui";
import { EXTENDED_VOCABULARY, TABLE_SIZE_PRESETS } from "@/content/experiments/embeddings/presets";
import { BYTES_PER_VALUE, formatBytes, memoryBytes, parameterCount, resizeTable } from "@/lib/embeddings/table";
import type { Matrix } from "@/lib/embeddings/vector-math";
import { DIMENSION_LIMITS, type DimensionAction, type DimensionState } from "./lab-state";
import { MatrixGrid } from "@/components/experiments/shared/MatrixGrid";

interface DimensionExplorerProps {
  state: DimensionState;
  dispatch: Dispatch<DimensionAction>;
  /** The shared example table (with any edits), shown in the top-left block. */
  baseTable: Matrix;
}

const count = (value: number) => value.toLocaleString("en-US");

/** Matrix size explorer: how V and d set the shape, parameter count and memory of E. */
export function DimensionExplorer({ state, dispatch, baseTable }: DimensionExplorerProps) {
  const vId = useId();
  const dId = useId();
  const { v, d } = state;
  const { values, fromBase } = useMemo(() => resizeTable(baseTable, v, d), [baseTable, v, d]);
  const filler = fromBase.map((row) => row.map((isBase) => !isBase));
  const hasFiller = filler.some((row) => row.some(Boolean));

  const sliders = [
    { id: vId, label: "Vocabulary size V (rows)", value: v, limits: DIMENSION_LIMITS.v, action: "setV" as const },
    { id: dId, label: "Embedding dimension d (columns)", value: d, limits: DIMENSION_LIMITS.d, action: "setD" as const },
  ];

  return (
    <div className="flex flex-col gap-6">
      <div className="grid gap-6 xl:grid-cols-[minmax(0,1.15fr)_minmax(0,1fr)] xl:items-start">
        <Panel
          title="Shape of E"
          headingId="dimension-shape-heading"
          aside={<Badge>Educational values</Badge>}
          description="Change V and d and watch the matrix and its cost change."
        >
          <div className="grid gap-4 sm:grid-cols-2">
            {sliders.map((slider) => (
              <div key={slider.id} className="flex flex-col gap-1.5">
                <div className="flex items-baseline justify-between gap-2">
                  <label htmlFor={slider.id} className="text-sm font-medium text-fg">
                    {slider.label}
                  </label>
                  <output htmlFor={slider.id} className="font-mono text-sm text-blue-300">
                    {slider.value}
                  </output>
                </div>
                <input
                  id={slider.id}
                  type="range"
                  min={slider.limits.min}
                  max={slider.limits.max}
                  step={1}
                  value={slider.value}
                  onChange={(event) => dispatch({ type: slider.action, value: Number(event.target.value) })}
                  className="w-full accent-blue-500"
                />
                <p className="text-xs text-muted">
                  {slider.limits.min} to {slider.limits.max} here, so every cell stays readable.
                </p>
              </div>
            ))}
          </div>

          <StatList
            label="Table size"
            stats={[
              { label: "Shape V × d", value: `${v} × ${d}` },
              { label: "Parameters", value: count(parameterCount(v, d)), hint: "learned numbers" },
              { label: "Memory, FP32", value: formatBytes(memoryBytes(v, d, BYTES_PER_VALUE.fp32)), hint: "4 bytes each" },
              { label: "Memory, FP16", value: formatBytes(memoryBytes(v, d, BYTES_PER_VALUE.fp16)), hint: "2 bytes each" },
            ]}
          />

          <MatrixGrid
            id="dimension-matrix"
            caption={`E: ${v} × ${d}`}
            rowLabels={EXTENDED_VOCABULARY}
            columnLabels={Array.from({ length: d }, (_, i) => `dim ${i}`)}
            values={values}
            fillerCells={filler}
            compact
          />
          <p className="text-xs leading-5 text-muted">
            {hasFiller
              ? "Upright numbers are the example table from the Lookup explorer. Italic, dimmer numbers are random illustrative values for the rows and columns you added, standing in for a freshly initialised table."
              : "These are the example values from the Lookup explorer, cropped to the size you chose."}
          </p>
        </Panel>

        <Panel title="What the size costs" headingId="dimension-cost-heading" className="xl:sticky xl:top-20">
          <Insight title="V rows: one per token the tokenizer can produce">
            The tokenizer fixes V. A larger vocabulary gives shorter token sequences, but every extra token adds a whole
            row of d numbers to store and train.
          </Insight>
          <Insight title="d columns: the width of the whole model">
            d is chosen by the model designer, and it is also the vector width every later layer works with. Wider
            vectors can hold more information but cost more memory and computation everywhere, not just here.
          </Insight>
          <Insight title="Memory grows with V × d">
            Stored as FP32, each number takes 4 bytes; FP16 or BF16 halve that. Training needs several times more than
            the table itself: a gradient for every value and, with an optimiser such as Adam, two more values each.
          </Insight>
        </Panel>
      </div>

      <Panel
        title="At real scale"
        headingId="dimension-scale-heading"
        aside={<Badge>Illustrative sizes</Badge>}
        description="Sizes in the range real models use, calculated, not drawn. They are typical values, not any particular model's."
      >
        <DataTable
          id="dimension-sizes"
          caption="Embedding table size and memory"
          columns={["Table", "V", "d", "Parameters (V × d)", "FP32", "FP16"]}
          rows={TABLE_SIZE_PRESETS.map((preset) => [
            preset.label,
            count(preset.v),
            count(preset.d),
            count(parameterCount(preset.v, preset.d)),
            formatBytes(memoryBytes(preset.v, preset.d, BYTES_PER_VALUE.fp32)),
            formatBytes(memoryBytes(preset.v, preset.d, BYTES_PER_VALUE.fp16)),
          ])}
        />
      </Panel>
    </div>
  );
}
