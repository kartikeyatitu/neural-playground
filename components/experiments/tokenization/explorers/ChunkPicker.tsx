import { useId } from "react";
import { showWhitespace } from "@/lib/tokenization/unicode";
import { pillClass } from "../lab-ui";

interface ChunkPickerProps {
  chunks: readonly string[];
  focus: number;
  onFocus: (index: number) => void;
  label: string;
}

const MAX_CHUNKS = 60;

/** Lets learners pick which word (pre-tokenized chunk) to examine in detail. */
export function ChunkPicker({ chunks, focus, onFocus, label }: ChunkPickerProps) {
  const labelId = useId();
  return (
    <div className="flex flex-col gap-2">
      <p id={labelId} className="text-sm font-medium text-fg">
        {label}
      </p>
      <div role="group" aria-labelledby={labelId} className="flex flex-wrap gap-1.5">
        {chunks.slice(0, MAX_CHUNKS).map((chunk, index) => (
          <button
            key={index}
            type="button"
            aria-pressed={index === focus}
            onClick={() => onFocus(index)}
            className={`${pillClass(index === focus)} font-mono whitespace-pre`}
          >
            {showWhitespace(chunk)}
          </button>
        ))}
      </div>
      {chunks.length > MAX_CHUNKS && <p className="text-xs text-muted">Showing the first {MAX_CHUNKS} chunks.</p>}
    </div>
  );
}
