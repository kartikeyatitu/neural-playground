import { useState } from "react";
import type { LatticeEdge, UnigramLattice, UnigramPath, UnigramTrace } from "@/lib/tokenization/types";
import { Badge } from "../Panel";
import { Insight, SubHeading } from "../lab-ui";
import { ChunkPicker } from "./ChunkPicker";

interface UnigramExplorerProps {
  trace: UnigramTrace;
  focus: number;
  onFocus: (index: number) => void;
}

const MAX_LANES = 8;

const sameEdge = (a: LatticeEdge, b: LatticeEdge) => a.start === b.start && a.end === b.end;
const describePath = (path: UnigramPath) => path.pieces.map((edge) => (edge.unknown ? `<unk>(${edge.piece})` : edge.piece)).join(" | ");
const samePieces = (a: UnigramPath, b: UnigramPath) =>
  a.pieces.length === b.pieces.length && a.pieces.every((edge, index) => b.pieces[index] && sameEdge(edge, b.pieces[index]));

/**
 * Packs edges into rows so none overlap. The highlighted path always gets the first row,
 * so it reads left to right as one unbroken line.
 */
function layoutLanes(lattice: UnigramLattice, highlighted: UnigramPath): LatticeEdge[][] {
  const lanes: LatticeEdge[][] = [[...highlighted.pieces]];
  const others = lattice.edges
    .filter((edge) => !highlighted.pieces.some((piece) => sameEdge(piece, edge)))
    .sort((a, b) => a.start - b.start || b.end - a.end);
  for (const edge of others) {
    const lane = lanes.slice(1).find((candidate) => (candidate.at(-1)?.end ?? 0) <= edge.start);
    if (lane) lane.push(edge);
    else lanes.push([edge]);
  }
  return lanes;
}

function LatticeView({ lattice, highlighted }: { lattice: UnigramLattice; highlighted: UnigramPath }) {
  const lanes = layoutLanes(lattice, highlighted);
  const shown = lanes.slice(0, MAX_LANES);
  const hidden = lanes.slice(MAX_LANES).reduce((sum, lane) => sum + lane.length, 0);
  const columns = lattice.characters.length;

  return (
    <div className="flex flex-col gap-2">
      <div className="overflow-x-auto rounded-xl border border-line bg-canvas/50 p-3">
        <div
          role="img"
          aria-label={`Segmentation lattice for “${lattice.chunk}”: ${lattice.edges.length} candidate pieces. Highlighted path: ${describePath(highlighted)}.`}
          className="grid gap-1"
          style={{ gridTemplateColumns: `repeat(${columns}, minmax(2.25rem, 1fr))`, minWidth: `${columns * 2.5}rem` }}
        >
          {lattice.characters.map((char, index) => (
            <span
              key={`char-${index}`}
              style={{ gridColumn: `${index + 1}`, gridRow: 1 }}
              className="flex flex-col items-center border-b border-line pb-1 font-mono text-sm text-fg"
            >
              {char}
              <span className="text-[10px] text-muted">{index}</span>
            </span>
          ))}
          {shown.map((lane, laneIndex) =>
            lane.map((edge) => {
              const onPath = laneIndex === 0;
              return (
                <span
                  key={`${edge.start}-${edge.end}`}
                  style={{ gridColumn: `${edge.start + 1} / ${edge.end + 1}`, gridRow: laneIndex + 2 }}
                  className={`flex min-w-0 flex-col items-center justify-center rounded-md border px-1 py-0.5 text-center ${
                    edge.unknown
                      ? "border-dashed border-amber-300/70 text-amber-200"
                      : onPath
                        ? "border-accent bg-accent/25 text-fg"
                        : "border-line bg-surface text-muted"
                  }`}
                >
                  <span className="max-w-full truncate font-mono text-xs">{edge.unknown ? "<unk>" : edge.piece}</span>
                  <span className="font-mono text-[10px] tabular-nums opacity-80">{edge.score}</span>
                </span>
              );
            }),
          )}
        </div>
      </div>
      <p className="text-xs text-muted">
        Each bar is a vocabulary piece covering those characters, with its log probability. The top row is the
        highlighted path.
        {hidden > 0 && ` ${hidden} more candidate pieces are not drawn.`}
      </p>
    </div>
  );
}

/** Lattice, ranked candidate paths and a greedy comparison for one word. */
function LatticeDetail({ lattice }: { lattice: UnigramLattice }) {
  const [selected, setSelected] = useState(0);
  const best = lattice.paths[0];
  const highlighted = lattice.paths[selected] ?? best;
  if (!best || !highlighted) return null;
  const greedyMatches = samePieces(lattice.greedy, best);

  return (
    <div className="flex flex-col gap-5">
      <LatticeView lattice={lattice} highlighted={highlighted} />

      <div className="grid gap-5 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <div className="flex flex-col gap-2">
          <SubHeading>Candidate paths, best first</SubHeading>
          <ol className="flex flex-col gap-1.5">
            {lattice.paths.map((path, index) => (
              <li key={index}>
                <button
                  type="button"
                  aria-pressed={index === selected}
                  onClick={() => setSelected(index)}
                  className={`flex w-full flex-wrap items-center justify-between gap-2 rounded-lg border px-3 py-2 text-left focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent ${
                    index === selected ? "border-accent bg-accent/10" : "border-line hover:bg-canvas"
                  }`}
                >
                  <span className="font-mono text-sm break-all text-fg">{describePath(path)}</span>
                  <span className="flex items-center gap-2">
                    {index === 0 && <span className="text-xs text-blue-300">chosen (Viterbi)</span>}
                    <span className="font-mono text-sm text-muted tabular-nums">{path.score}</span>
                  </span>
                </button>
              </li>
            ))}
          </ol>
          <p className="text-xs text-muted">
            A path’s score is the sum of its pieces’ log probabilities; closer to 0 is more likely. Select a path to
            highlight it in the lattice.
          </p>
        </div>

        <Insight title={greedyMatches ? "Greedy gives the same answer here" : "Greedy longest-match would differ"}>
          <p>
            Greedy (WordPiece-style) takes the longest piece at each step:{" "}
            <span className="font-mono text-fg">{describePath(lattice.greedy)}</span>, score{" "}
            <span className="font-mono text-fg">{lattice.greedy.score}</span>.
          </p>
          <p className="mt-2">
            {greedyMatches
              ? "Unigram compares whole paths, so it can disagree with greedy matching. Try “transformer” in the English example."
              : `Unigram scores the whole path, so it prefers ${describePath(best)} (${best.score}) even though its first piece is shorter.`}
          </p>
        </Insight>
      </div>
    </div>
  );
}

/** Unigram: every way to split the selected word, and why one wins. */
export function UnigramExplorer({ trace, focus, onFocus }: UnigramExplorerProps) {
  const index = Math.min(focus, trace.lattices.length - 1);
  const lattice = trace.lattices[index];
  if (!lattice) {
    return <p className="text-sm text-muted">Run the lab with some text to see the Unigram lattice.</p>;
  }

  return (
    <div className="flex flex-col gap-5">
      <ChunkPicker chunks={trace.lattices.map((item) => item.chunk)} focus={index} onFocus={onFocus} label="Word to examine" />
      <div className="flex flex-wrap items-center gap-2">
        <SubHeading>Segmentation lattice for “{lattice.chunk}”</SubHeading>
        <Badge>Illustrative scores</Badge>
      </div>
      {/* key: a new word starts with its best path selected. */}
      <LatticeDetail key={`${index}-${lattice.chunk}`} lattice={lattice} />
    </div>
  );
}
