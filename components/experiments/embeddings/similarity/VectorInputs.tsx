import { useId, type Dispatch } from "react";
import { BUTTON, pillClass } from "@/components/experiments/tokenization/lab-ui";
import { SIMILARITY_PRESETS } from "@/content/experiments/embeddings/similarity-presets";
import { canScale } from "@/lib/embeddings/similarity";
import { NumberField } from "@/components/experiments/shared/NumberField";
import { COORDINATE_LIMIT, SCALE_FACTORS, type ScaleFactor, type SimilarityAction, type SimilarityState } from "../similarity-state";

const SCALE_LABELS: Record<ScaleFactor, string> = { 2: "B × 2", 0.5: "B × ½", [-1]: "B × (−1)" };

const VECTORS = [
  { name: "a", label: "A", swatch: "bg-blue-400" },
  { name: "b", label: "B", swatch: "bg-amber-300" },
] as const;

/** Coordinate fields for A and B, presets, scaling buttons and the projection toggle. */
export function VectorInputs({ state, dispatch }: { state: SimilarityState; dispatch: Dispatch<SimilarityAction> }) {
  const projectionId = useId();
  const blocked = SCALE_FACTORS.filter((factor) => !canScale(state.b, factor, COORDINATE_LIMIT));

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap gap-6">
        {VECTORS.map((vector) => (
          <fieldset key={vector.name} className="flex flex-col gap-1.5">
            <legend className="mb-1.5 flex items-center gap-2 text-sm font-medium text-fg">
              <span aria-hidden="true" className={`size-2.5 rounded-full ${vector.swatch}`} />
              Vector {vector.label}
            </legend>
            <div className="flex items-end gap-2">
              {(["x", "y"] as const).map((axis, index) => (
                <label key={axis} className="flex flex-col gap-1 text-xs text-muted">
                  {axis}
                  <NumberField
                    label={`${vector.label}, ${axis} coordinate`}
                    value={state[vector.name][index] ?? 0}
                    onInput={(raw) => dispatch({ type: "setCoordinate", vector: vector.name, index: index as 0 | 1, raw })}
                  />
                </label>
              ))}
            </div>
          </fieldset>
        ))}
      </div>
      <p className="-mt-2 text-xs text-muted">Coordinates from −{COORDINATE_LIMIT} to {COORDINATE_LIMIT}, so both vectors stay on the plot.</p>

      <div role="group" aria-label="Example vector pairs" className="flex flex-wrap gap-2">
        {SIMILARITY_PRESETS.map((preset) => (
          <button
            key={preset.id}
            type="button"
            aria-pressed={state.preset === preset.id}
            onClick={() => dispatch({ type: "loadPreset", id: preset.id })}
            className={pillClass(state.preset === preset.id)}
          >
            {preset.label}
          </button>
        ))}
      </div>

      <div className="flex flex-col gap-2">
        <div role="group" aria-label="Scale vector B" className="flex flex-wrap items-center gap-2">
          <span className="text-sm text-muted">Scale B:</span>
          {SCALE_FACTORS.map((factor) => (
            <button
              key={factor}
              type="button"
              disabled={blocked.includes(factor)}
              onClick={() => dispatch({ type: "scaleB", factor })}
              className={BUTTON.secondary}
            >
              {SCALE_LABELS[factor]}
            </button>
          ))}
          <button type="button" onClick={() => dispatch({ type: "reset" })} className={BUTTON.ghost}>
            Reset
          </button>
        </div>
        {blocked.length > 0 && (
          <p className="text-xs text-muted">
            {blocked.map((factor) => SCALE_LABELS[factor]).join(" and ")} would take B off the plot or below 0.01, so{" "}
            {blocked.length === 1 ? "it is" : "they are"} turned off.
          </p>
        )}
      </div>

      <label htmlFor={projectionId} className="flex items-center gap-2 text-sm text-fg">
        <input
          id={projectionId}
          type="checkbox"
          checked={state.showProjection}
          onChange={() => dispatch({ type: "toggleProjection" })}
          className="size-4 accent-blue-500"
        />
        Show the projection of A onto B
      </label>
    </div>
  );
}
