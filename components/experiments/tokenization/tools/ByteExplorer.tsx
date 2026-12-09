import { useMemo } from "react";
import { finalSymbols, symbolBytes } from "@/lib/tokenization/bpe";
import { tokenize } from "@/lib/tokenization/lab";
import { analyzeGraphemes, byteRole, formatByte, showWhitespace, textStats, unicodeObservations } from "@/lib/tokenization/unicode";
import { StatList, SubHeading } from "../lab-ui";
import { tokenColorClasses } from "../token-colors";

const MAX_GRAPHEMES = 80;

const ROLE_MARK = { ascii: "A", lead: "L", continuation: "C" } as const;

/** For each byte of the text, the index of the byte-level BPE token that contains it. */
function byteTokenIndices(text: string): number[] {
  const result = tokenize(text, "bpe", "byte");
  if (result.trace.kind !== "bpe") return [];
  const owners: number[] = [];
  let tokenIndex = 0;
  for (const symbols of finalSymbols(result.trace)) {
    for (const symbol of symbols) {
      for (let count = symbolBytes(symbol).length; count > 0; count -= 1) owners.push(tokenIndex);
      tokenIndex += 1;
    }
  }
  return owners;
}

/** Characters → code points → UTF-8 bytes, with byte-level BPE token boundaries on top. */
export function ByteExplorer({ text }: { text: string }) {
  const graphemes = useMemo(() => analyzeGraphemes(text), [text]);
  const owners = useMemo(() => byteTokenIndices(text), [text]);
  const stats = textStats(text);
  const observations = unicodeObservations(text);
  const byteTokens = owners.length === 0 ? 0 : (owners.at(-1) ?? 0) + 1;

  if (text.length === 0) {
    return <p className="text-sm text-muted">Run the lab with some text to explore its characters and bytes.</p>;
  }

  return (
    <div className="flex flex-col gap-5">
      <StatList
        label="Ways of counting this text"
        stats={[
          { label: "JS .length", value: stats.utf16Units, hint: "UTF-16 code units" },
          { label: "Code points", value: stats.codePoints, hint: "Unicode characters" },
          { label: "Visible characters", value: stats.graphemes, hint: "Grapheme clusters" },
          { label: "UTF-8 bytes", value: stats.utf8Bytes, hint: `${byteTokens} byte-level BPE tokens` },
        ]}
      />

      {observations.length > 0 && (
        <div className="flex flex-col gap-1.5 rounded-xl border-l-2 border-amber-300/70 bg-canvas/60 px-4 py-3">
          <p className="text-sm font-medium text-fg">Worth noticing in this text</p>
          <ul className="flex list-disc flex-col gap-1 pl-5 text-sm leading-6 text-muted">
            {observations.map((observation) => (
              <li key={observation.id}>{observation.message}</li>
            ))}
          </ul>
        </div>
      )}

      <dl className="grid gap-3 text-sm leading-6 md:grid-cols-2 xl:grid-cols-4">
        <div>
          <dt className="font-medium text-fg">UTF-16 code units</dt>
          <dd className="text-muted">What JavaScript’s .length counts. Characters beyond U+FFFF, such as most emoji, take two.</dd>
        </div>
        <div>
          <dt className="font-medium text-fg">Code points</dt>
          <dd className="text-muted">Unicode’s numbered characters, written U+0928. One visible character can be several.</dd>
        </div>
        <div>
          <dt className="font-medium text-fg">UTF-8 bytes</dt>
          <dd className="text-muted">How text is stored: 1 byte for ASCII, 3 for Devanagari, 4 for most emoji.</dd>
        </div>
        <div>
          <dt className="font-medium text-fg">Tokens</dt>
          <dd className="text-muted">Depend on the tokenizer. Byte-level tokens can even split one character.</dd>
        </div>
      </dl>

      <div className="flex flex-col gap-2">
        <SubHeading>Each visible character, its code points and bytes</SubHeading>
        <ol className="grid grid-cols-[repeat(auto-fill,minmax(9.5rem,1fr))] gap-2">
          {graphemes.slice(0, MAX_GRAPHEMES).map((grapheme, index) => {
            const byteCount = grapheme.codePoints.reduce((sum, point) => sum + point.bytes.length, 0);
            const tokenSet = owners.slice(grapheme.byteStart, grapheme.byteStart + byteCount);
            const firstToken = tokenSet[0] ?? 0;
            const tokenSpan = (tokenSet.at(-1) ?? firstToken) - firstToken + 1;
            let byteOffset = grapheme.byteStart;
            return (
              <li key={index} className="flex flex-col gap-2 rounded-xl border border-line bg-canvas/50 p-2.5">
                <div className="flex items-baseline justify-between gap-2">
                  <span className="font-mono text-2xl leading-none whitespace-pre text-fg">{showWhitespace(grapheme.text)}</span>
                  <span className="text-[11px] text-muted">
                    {grapheme.codePoints.length} cp · {byteCount} B
                  </span>
                </div>
                <ul className="flex flex-col gap-1.5">
                  {grapheme.codePoints.map((point, pointIndex) => (
                    <li key={pointIndex} className="flex flex-col gap-1">
                      <span className="font-mono text-[11px] text-blue-300">
                        {point.codePoint}
                        {point.utf16Units === 2 && <span className="text-muted"> · 2 UTF-16 units</span>}
                      </span>
                      <span className="flex flex-wrap gap-1">
                        {point.bytes.map((byte, byteIndex) => {
                          const owner = owners[byteOffset] ?? 0;
                          byteOffset += 1;
                          const role = byteRole(byte);
                          return (
                            <span
                              key={byteIndex}
                              title={`Byte ${formatByte(byte)} (${role}), in byte-level token ${owner + 1}`}
                              className={`flex flex-col items-center rounded border px-1 font-mono text-xs ${tokenColorClasses(owner)}`}
                            >
                              {formatByte(byte)}
                              <span className="text-[9px] opacity-70">{ROLE_MARK[role]}</span>
                            </span>
                          );
                        })}
                      </span>
                    </li>
                  ))}
                </ul>
                {tokenSpan > 1 && (
                  <p className="text-[11px] leading-4 text-amber-200">Split across {tokenSpan} byte-level tokens</p>
                )}
              </li>
            );
          })}
        </ol>
        {graphemes.length > MAX_GRAPHEMES && (
          <p className="text-xs text-muted">Showing the first {MAX_GRAPHEMES} characters.</p>
        )}
        <p className="text-xs leading-5 text-muted">
          Byte colours show which byte-level BPE token (this lab’s, see the BPE explorer) contains each byte. A = ASCII
          byte (0xxxxxxx), L = lead byte that starts a multi-byte character (11xxxxxx), C = continuation byte
          (10xxxxxx). cp = code points, B = bytes.
        </p>
      </div>
    </div>
  );
}
