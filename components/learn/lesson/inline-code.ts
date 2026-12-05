export type InlineSegment = { kind: "text"; value: string } | { kind: "code"; value: string };

/**
 * Splits lesson text on `backtick` spans. Deliberately tiny: no HTML or Markdown is
 * interpreted, so lesson strings can never inject markup. An unmatched backtick is
 * kept as plain text.
 */
export function parseInlineCode(text: string): InlineSegment[] {
  return text
    .split(/(`[^`]+`)/)
    .filter((part) => part !== "")
    .map((part) =>
      part.length > 2 && part.startsWith("`") && part.endsWith("`")
        ? { kind: "code", value: part.slice(1, -1) }
        : { kind: "text", value: part },
    );
}
