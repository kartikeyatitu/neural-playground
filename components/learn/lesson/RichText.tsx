import { parseInlineCode } from "./inline-code";

/**
 * Lesson text with `backtick` spans rendered as inline code. Spaces inside code are preserved
 * (pre-wrap), and a span too long for a narrow screen wraps at a space instead of overflowing.
 */
export function RichText({ text }: { text: string }) {
  return (
    <>
      {parseInlineCode(text).map((segment, index) =>
        segment.kind === "code" ? (
          <code
            key={index}
            className="rounded bg-canvas px-1.5 py-0.5 font-mono text-[0.875em] whitespace-pre-wrap text-blue-300"
          >
            {segment.value}
          </code>
        ) : (
          segment.value
        ),
      )}
    </>
  );
}
