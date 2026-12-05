import { lookup } from "./text-processing";
import type { LatticeEdge, UnigramLattice, UnigramPath } from "./types";

/**
 * Unigram language-model tokenization (Kudo, 2018), as in SentencePiece.
 * Each vocabulary piece has a log probability. Every way of covering the text with pieces is
 * a path through a lattice, and a path's score is the sum of its pieces' log probabilities.
 * The tokenizer picks the highest-scoring path (Viterbi). This module also returns the next
 * best paths and a greedy longest-match path so learners can compare them.
 */

export interface UnigramModel {
  /** piece → log probability */
  scores: Readonly<Record<string, number>>;
  unknownToken: string;
  /** Score for a character with no piece: the lowest score minus 10, as SentencePiece does. */
  unknownScore: number;
  maxPieceLength: number;
}

export function buildLattice(chunk: string, model: UnigramModel): LatticeEdge[] {
  const characters = Array.from(chunk);
  const edges: LatticeEdge[] = [];
  for (let start = 0; start < characters.length; start += 1) {
    let hasSingle = false;
    const limit = Math.min(characters.length, start + model.maxPieceLength);
    for (let end = start + 1; end <= limit; end += 1) {
      const piece = characters.slice(start, end).join("");
      const score = lookup(model.scores, piece);
      if (score !== undefined) {
        edges.push({ start, end, piece, score, unknown: false });
        if (end === start + 1) hasSingle = true;
      }
    }
    // Every position needs at least one way forward; an unknown character gets a penalty.
    if (!hasSingle) {
      edges.push({ start, end: start + 1, piece: characters[start] ?? "", score: model.unknownScore, unknown: true });
    }
  }
  return edges;
}

const round = (value: number) => Math.round(value * 1000) / 1000;

/** Exact k-best paths by dynamic programming: keep the k best partial paths ending at each position. */
export function bestPaths(length: number, edges: readonly LatticeEdge[], k: number): UnigramPath[] {
  const best: UnigramPath[][] = Array.from({ length: length + 1 }, () => []);
  best[0] = [{ pieces: [], score: 0 }];
  for (let end = 1; end <= length; end += 1) {
    const candidates: UnigramPath[] = [];
    for (const edge of edges) {
      if (edge.end !== end) continue;
      for (const path of best[edge.start] ?? []) {
        candidates.push({ pieces: [...path.pieces, edge], score: round(path.score + edge.score) });
      }
    }
    candidates.sort((a, b) => b.score - a.score || a.pieces.length - b.pieces.length);
    best[end] = candidates.slice(0, k);
  }
  return best[length] ?? [];
}

/** Greedy longest match over the same pieces, for contrast with Viterbi. */
export function greedyPath(length: number, edges: readonly LatticeEdge[]): UnigramPath {
  const pieces: LatticeEdge[] = [];
  let position = 0;
  while (position < length) {
    let longest: LatticeEdge | undefined;
    for (const edge of edges) {
      if (edge.start === position && (!longest || edge.end > longest.end)) longest = edge;
    }
    if (!longest) break;
    pieces.push(longest);
    position = longest.end;
  }
  return { pieces, score: round(pieces.reduce((sum, edge) => sum + edge.score, 0)) };
}

export function unigramLattice(chunk: string, model: UnigramModel, k = 5): UnigramLattice {
  const characters = Array.from(chunk);
  const edges = buildLattice(chunk, model);
  return {
    chunk,
    characters,
    edges,
    paths: bestPaths(characters.length, edges, k),
    greedy: greedyPath(characters.length, edges),
  };
}

/** Joins runs of unknown characters into one unknown token, as SentencePiece does. */
export function fuseUnknown(pieces: readonly LatticeEdge[]): LatticeEdge[] {
  const fused: LatticeEdge[] = [];
  for (const piece of pieces) {
    const previous = fused.at(-1);
    if (piece.unknown && previous?.unknown) {
      fused[fused.length - 1] = { ...previous, end: piece.end, piece: previous.piece + piece.piece };
    } else {
      fused.push(piece);
    }
  }
  return fused;
}
