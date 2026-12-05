import type { TokenPiece } from "@/content/lessons/types";

const SPACE_MARK = "␣";

/** Visible rendering: spaces become ␣ so learners can see which token owns the space. */
function VisibleText({ text }: { text: string }) {
  return (
    <>
      {text.split(/( )/).map((part, index) =>
        part === " " ? (
          <span key={index} className="text-muted">
            {SPACE_MARK}
          </span>
        ) : (
          part
        ),
      )}
    </>
  );
}

/** What a screen reader hears instead of "open box": e.g. " cat" → "space cat". */
function spokenText(text: string): string {
  return text.replace(/ /g, "space ").trim();
}

/** A row of token chips, each optionally showing its ID underneath. */
export function TokenSequence({ pieces, label }: { pieces: readonly TokenPiece[]; label: string }) {
  return (
    <ol aria-label={label} className="flex flex-wrap gap-x-1.5 gap-y-2">
      {pieces.map((piece, index) => (
        <li key={index} className="flex flex-col items-center gap-1">
          <span
            className={`rounded-md border px-2 py-1 font-mono text-sm whitespace-pre ${
              piece.special
                ? "border-dashed border-blue-300/60 text-blue-300"
                : "border-line bg-canvas text-fg"
            }`}
          >
            <span aria-hidden="true">
              <VisibleText text={piece.text} />
            </span>
            <span className="sr-only">
              {piece.special ? `special token ${piece.text}` : spokenText(piece.text)}
            </span>
          </span>
          {piece.id !== undefined && (
            <span className="font-mono text-xs text-muted tabular-nums">
              <span className="sr-only">ID </span>
              {piece.id}
            </span>
          )}
        </li>
      ))}
    </ol>
  );
}

export function hasVisibleSpace(pieces: readonly TokenPiece[]): boolean {
  return pieces.some((piece) => piece.text.includes(" "));
}

/** Legend explaining the ␣ marker. */
export function SpaceLegend() {
  return (
    <p className="text-xs text-muted">
      <span aria-hidden="true" className="font-mono">
        {SPACE_MARK}
      </span>{" "}
      marks a space that is part of the token.
    </p>
  );
}
