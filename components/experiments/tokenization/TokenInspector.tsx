import type { Token, TokenizationResult } from "@/lib/tokenization/types";
import { formatByte, showWhitespace, utf8BytesOf } from "@/lib/tokenization/unicode";
import { Panel } from "./Panel";
import { BUTTON, EmptyState } from "./lab-ui";
import { tokenColorClasses, UNKNOWN_TOKEN_CLASSES } from "./token-colors";

interface TokenInspectorProps {
  result: TokenizationResult;
  index: number | null;
  onClear: () => void;
}

const KIND_LABELS: Record<Token["kind"], string> = {
  word: "Whole word",
  subword: "Subword (starts a word)",
  continuation: "Subword (continues a word)",
  character: "Single character",
  byte: "Byte sequence (not a complete character)",
  punctuation: "Punctuation or symbol",
  number: "Number",
  whitespace: "Whitespace",
  unknown: "Unknown token",
};

/** Details for the selected token. Updates are announced politely to screen readers. */
export function TokenInspector({ result, index, onClear }: TokenInspectorProps) {
  const token = index === null ? undefined : result.tokens[index];
  const chunkTokens = token ? result.tokens.filter((other) => other.chunkIndex === token.chunkIndex) : [];
  const positionInChunk = token ? chunkTokens.indexOf(token) : -1;
  const chunk = token ? (result.preTokens[token.chunkIndex] ?? "") : "";
  const bytes = token ? (token.bytes ?? utf8BytesOf(token.source)) : [];

  return (
    <Panel
      title="Token inspector"
      headingId="lab-inspector-heading"
      aside={
        token ? (
          <button type="button" onClick={onClear} className={BUTTON.ghost}>
            Clear selection
          </button>
        ) : undefined
      }
    >
      <div aria-live="polite">
        {!token || index === null ? (
          <EmptyState title="Select a token to inspect it.">
            Choose any chip in the Tokens panel. Its details and role appear here.
          </EmptyState>
        ) : (
          <dl className="grid grid-cols-1 gap-x-4 gap-y-3 text-sm sm:grid-cols-[8rem_minmax(0,1fr)]">
            <dt className="text-muted">Token</dt>
            <dd className="flex flex-wrap items-center gap-2">
              <span
                className={`inline-block rounded-md border px-2 py-0.5 font-mono whitespace-pre ${
                  token.kind === "unknown" ? UNKNOWN_TOKEN_CLASSES : tokenColorClasses(index)
                }`}
              >
                {showWhitespace(token.display)}
              </span>
            </dd>

            <dt className="text-muted">Token ID</dt>
            <dd className="font-mono text-fg tabular-nums">
              {token.id} <span className="font-sans text-xs text-muted">in this lab’s {result.config.label} vocabulary</span>
            </dd>

            <dt className="text-muted">Position</dt>
            <dd className="text-fg">
              Token {index + 1} of {result.tokens.length}
              {chunkTokens.length > 1 && (
                <span className="text-muted">
                  {" "}
                  · piece {positionInChunk + 1} of {chunkTokens.length} in{" "}
                  <span className="font-mono whitespace-pre">“{showWhitespace(chunk)}”</span>
                </span>
              )}
            </dd>

            <dt className="text-muted">Type</dt>
            <dd className="text-fg">{KIND_LABELS[token.kind]}</dd>

            {token.source !== token.display && (
              <>
                <dt className="text-muted">Stands for</dt>
                <dd className="font-mono whitespace-pre-wrap text-fg">“{showWhitespace(token.source)}”</dd>
              </>
            )}

            <dt className="text-muted">Vocabulary</dt>
            <dd className="leading-6 text-fg">{token.note}</dd>

            <dt className="text-muted">UTF-8 bytes</dt>
            <dd className="flex flex-wrap gap-1 font-mono text-xs text-muted">
              {bytes.slice(0, 24).map((byte, byteIndex) => (
                <span key={byteIndex} className="rounded border border-line px-1 py-0.5">
                  {formatByte(byte)}
                </span>
              ))}
              {bytes.length > 24 && <span>…</span>}
              <span className="font-sans">
                ({bytes.length} {bytes.length === 1 ? "byte" : "bytes"})
              </span>
            </dd>
          </dl>
        )}
      </div>
    </Panel>
  );
}
