import type { WordPieceTrace } from "@/lib/tokenization/types";
import { Insight, PlainChip, SubHeading } from "../lab-ui";
import { ChunkPicker } from "./ChunkPicker";

interface WordPieceExplorerProps {
  trace: WordPieceTrace;
  focus: number;
  onFocus: (index: number) => void;
  unknownToken: string;
}

const MAX_ATTEMPTS = 40;

/**
 * Greedy longest-match-first, made visible: every substring the algorithm tried for the
 * selected word, whether it was in the vocabulary, and the pieces it kept.
 */
export function WordPieceExplorer({ trace, focus, onFocus, unknownToken }: WordPieceExplorerProps) {
  const segmentation = trace.words[focus] ?? trace.words[0];
  if (!segmentation) {
    return <p className="text-sm text-muted">Run the lab with some text to see WordPiece matching.</p>;
  }
  const { characters, attempts } = segmentation;
  const failed = segmentation.failedAt !== null;

  return (
    <div className="flex flex-col gap-5">
      <ChunkPicker
        chunks={trace.words.map((word) => word.word)}
        focus={Math.min(focus, trace.words.length - 1)}
        onFocus={onFocus}
        label="Word to examine"
      />

      <div className="flex flex-col gap-2">
        <SubHeading>
          Longest-match search for “{segmentation.word}”: {attempts.length}{" "}
          {attempts.length === 1 ? "lookup" : "lookups"}
        </SubHeading>
        {segmentation.tooLong ? (
          <p className="text-sm text-muted">
            The word is longer than 100 characters, so it becomes {unknownToken} without any lookups.
          </p>
        ) : (
          <ol aria-label="Vocabulary lookups in order" className="flex flex-col gap-1.5">
            {attempts.slice(0, MAX_ATTEMPTS).map((attempt, index) => (
              <li key={index} className="flex flex-wrap items-center gap-x-3 gap-y-1">
                <span className="w-8 shrink-0 text-right font-mono text-xs text-muted tabular-nums">{index + 1}</span>
                <span aria-hidden="true" className="flex max-w-full overflow-x-auto font-mono text-sm">
                  {characters.map((char, charIndex) => {
                    const inWindow = charIndex >= attempt.start && charIndex < attempt.end;
                    const consumed = charIndex < attempt.start;
                    return (
                      <span
                        key={charIndex}
                        className={`flex h-7 min-w-6 items-center justify-center border-y px-0.5 first:rounded-l-md first:border-l last:rounded-r-md last:border-r ${
                          inWindow
                            ? attempt.found
                              ? "border-accent bg-accent/25 text-fg"
                              : "border-line bg-canvas text-muted line-through"
                            : consumed
                              ? "border-line text-muted/50"
                              : "border-line text-muted"
                        }`}
                      >
                        {char}
                      </span>
                    );
                  })}
                </span>
                <span className="font-mono text-sm text-fg">{attempt.candidate}</span>
                <span className={`text-xs ${attempt.found ? "text-emerald-300" : "text-muted"}`}>
                  {attempt.found ? "✓ in vocabulary: keep it" : "✗ not in vocabulary"}
                </span>
              </li>
            ))}
            {attempts.length > MAX_ATTEMPTS && (
              <li className="pl-11 text-xs text-muted">…and {attempts.length - MAX_ATTEMPTS} more lookups</li>
            )}
          </ol>
        )}
      </div>

      <div className="flex flex-col gap-2">
        <SubHeading>Result</SubHeading>
        <div className="flex flex-wrap items-center gap-2">
          {failed ? (
            <>
              <PlainChip text={unknownToken} tone="unknown" />
              <span className="text-sm text-muted">
                {segmentation.tooLong
                  ? "Too long to split."
                  : `Nothing in the vocabulary starts with “${characters[segmentation.failedAt ?? 0] ?? ""}” at position ${(segmentation.failedAt ?? 0) + 1}, so the whole word becomes ${unknownToken}.`}
              </span>
            </>
          ) : (
            segmentation.pieces.map((piece, index) => <PlainChip key={index} text={piece} tone="accent" />)
          )}
        </div>
      </div>

      <div className="grid gap-3 md:grid-cols-3">
        <Insight title="Longest match first">
          From each position, WordPiece tries the longest remaining text and shortens it one character at a time
          until it finds a vocabulary entry. It never looks ahead to find a better overall split.
        </Insight>
        <Insight title="The ## prefix">
          Pieces after the first start with ##, meaning “joins the previous piece with no space”. So “##s” and “s” are
          different vocabulary entries.
        </Insight>
        <Insight title="No match at all">
          If no entry matches at some position, BERT-style WordPiece turns the whole word into {unknownToken}, even
          the parts it already matched. Try the Hindi or Emoji example.
        </Insight>
      </div>
    </div>
  );
}
