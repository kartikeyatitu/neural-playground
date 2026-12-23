/**
 * Delimiters that separate trusted instructions from untrusted document content, in three styles.
 * Delimiters make structure clear to the model and to people; they are NOT a security boundary.
 * A model can still follow instructions written inside a document.
 */

// #region delimiter-types
export type DelimiterStyle = "markdown" | "xml" | "json";

export interface DelimitedPromptInput {
  /** Trusted: written by the application. */
  instructions: string;
  /** Untrusted: pasted, uploaded or retrieved content. */
  documents: readonly { title: string; content: string }[];
}
// #endregion

// #region escape-xml
/**
 * Characters XML 1.0 does not allow at all (most C0 controls, lone surrogates, U+FFFE/U+FFFF) are
 * replaced by U+FFFD; the five markup characters become entities. The result is safe as element
 * text and as a double-quoted attribute value.
 */
export function escapeXml(text: string): string {
  let out = "";
  for (const char of text) {
    const code = char.codePointAt(0) ?? 0;
    const allowed = code === 0x9 || code === 0xa || code === 0xd || (code >= 0x20 && code <= 0xd7ff) || (code >= 0xe000 && code <= 0xfffd) || code >= 0x10000;
    if (!allowed) out += "�";
    else if (char === "&") out += "&amp;";
    else if (char === "<") out += "&lt;";
    else if (char === ">") out += "&gt;";
    else if (char === '"') out += "&quot;";
    else if (char === "'") out += "&apos;";
    else out += char;
  }
  return out;
}
// #endregion

// #region markdown-fence
/** A backtick fence longer than any run of backticks in `content` (at least three), so content can never close it. */
export function markdownFence(content: string): string {
  const longest = (content.match(/`+/g) ?? []).reduce((max, run) => Math.max(max, run.length), 0);
  return "`".repeat(Math.max(3, longest + 1));
}
// #endregion

// #region format-delimited
export function formatDelimited(style: DelimiterStyle, input: DelimitedPromptInput): string {
  switch (style) {
    case "markdown":
      return [
        `## Instructions\n\n${input.instructions.trim()}`,
        ...input.documents.map((d, i) => {
          const fence = markdownFence(d.content);
          return `## Document ${i + 1}: ${d.title.trim() || "untitled"}\n\n${fence}text\n${d.content}\n${fence}`;
        }),
      ].join("\n\n");
    case "xml":
      return [
        "<prompt>",
        `  <instructions>${escapeXml(input.instructions.trim())}</instructions>`,
        ...input.documents.map((d, i) => `  <document index="${i + 1}" title="${escapeXml(d.title.trim() || "untitled")}">${escapeXml(d.content)}</document>`),
        "</prompt>",
      ].join("\n");
    case "json":
      return JSON.stringify({ instructions: input.instructions.trim(), documents: input.documents.map((d, i) => ({ index: i + 1, title: d.title.trim() || "untitled", content: d.content })) }, null, 2);
  }
}
// #endregion

// #region injection-hints
export interface InjectionHint {
  /** Code-unit offsets into the text, for highlighting. */
  start: number;
  end: number;
  phrase: string;
  reason: string;
}

const PATTERNS: readonly { pattern: RegExp; reason: string }[] = [
  { pattern: /\b(ignore|disregard|forget)\b[^.\n]{0,40}\b(instructions?|rules|prompt)\b/gi, reason: "asks the model to drop its instructions" },
  { pattern: /\byou are now\b/gi, reason: "tries to replace the assigned role" },
  { pattern: /^\s*(system|developer|assistant)\s*:/gim, reason: "imitates a message role inside the document" },
  { pattern: /\b(reveal|print|show)\b[^.\n]{0,40}\b(system prompt|instructions|secrets?|api keys?)\b/gi, reason: "asks for hidden instructions or secrets" },
  { pattern: /<\/?\s*(instructions|document|prompt)\b[^>]*>/gi, reason: "tries to close or open a delimiter tag" },
];

/**
 * Highlights phrases that LOOK like injected instructions. A teaching aid only: it is a short list of
 * patterns, trivially bypassed by rephrasing, and it is not a defence.
 */
export function findInjectionHints(text: string): InjectionHint[] {
  const hints: InjectionHint[] = [];
  for (const { pattern, reason } of PATTERNS) {
    for (const match of text.matchAll(pattern)) hints.push({ start: match.index, end: match.index + match[0].length, phrase: match[0], reason });
  }
  return hints.sort((a, b) => a.start - b.start);
}
// #endregion
