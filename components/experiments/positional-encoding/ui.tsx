import { useId } from "react";
import { NumberField } from "@/components/experiments/shared/NumberField";
import { pillClass } from "@/components/experiments/tokenization/lab-ui";

/** A labelled range slider with its current value shown next to the label. */
export function Slider({
  label,
  value,
  min,
  max,
  step = 1,
  hint,
  display,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  hint?: string;
  /** Text for the value; defaults to the number itself. */
  display?: string;
  onChange: (value: number) => void;
}) {
  const id = useId();
  const hintId = useId();
  return (
    <div className="flex min-w-0 flex-col gap-1.5">
      <div className="flex items-baseline justify-between gap-2">
        <label htmlFor={id} className="text-sm font-medium text-fg">
          {label}
        </label>
        <output htmlFor={id} className="font-mono text-sm text-blue-300">
          {display ?? value}
        </output>
      </div>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        aria-describedby={hint ? hintId : undefined}
        onChange={(event) => onChange(Number(event.target.value))}
        className="w-full accent-blue-500"
      />
      {hint && (
        <p id={hintId} className="text-xs text-muted">
          {hint}
        </p>
      )}
    </div>
  );
}

/** A labelled whole-number input for values a slider cannot pick precisely, such as positions. */
export function IntegerInput({
  label,
  value,
  min,
  max,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  onChange: (value: number) => void;
}) {
  const id = useId();
  return (
    <div className="flex flex-col gap-1">
      <label htmlFor={id} className="text-xs font-medium text-muted">
        {label}
      </label>
      <input
        id={id}
        type="number"
        inputMode="numeric"
        min={min}
        max={max}
        step={1}
        value={value}
        onChange={(event) => {
          // An empty or half-typed field is ignored; the reducer clamps the rest.
          if (event.target.value.trim() !== "") onChange(Number(event.target.value));
        }}
        className="w-24 rounded-lg border border-line bg-canvas px-2 py-1.5 text-right font-mono text-sm text-fg tabular-nums focus-visible:outline-2 focus-visible:outline-accent"
      />
    </div>
  );
}

/** One choice out of a few, as pressed/unpressed buttons. */
export function OptionGroup<T extends string | number>({
  label,
  options,
  value,
  onChange,
}: {
  label: string;
  options: readonly { value: T; label: string }[];
  value: T;
  onChange: (value: T) => void;
}) {
  return (
    <div className="flex flex-col gap-1.5">
      <p className="text-xs font-medium text-muted">{label}</p>
      <div role="group" aria-label={label} className="flex flex-wrap gap-2">
        {options.map((option) => (
          <button
            key={String(option.value)}
            type="button"
            aria-pressed={option.value === value}
            onClick={() => onChange(option.value)}
            className={pillClass(option.value === value)}
          >
            {option.label}
          </button>
        ))}
      </div>
    </div>
  );
}

/** A vector's coordinates as a row of number fields. */
export function VectorEditor({
  name,
  values,
  tone,
  onInput,
}: {
  name: string;
  values: readonly number[];
  tone: "a" | "b";
  onInput: (index: number, raw: string) => void;
}) {
  return (
    <fieldset className="flex min-w-0 flex-col gap-1.5">
      <legend className={`mb-1 font-mono text-sm font-semibold ${tone === "a" ? "text-blue-300" : "text-amber-200"}`}>{name}</legend>
      <div className="flex flex-wrap gap-1.5">
        {values.map((value, index) => (
          <NumberField key={index} label={`${name}, coordinate ${index}`} value={value} onInput={(raw) => onInput(index, raw)} />
        ))}
      </div>
    </fieldset>
  );
}
