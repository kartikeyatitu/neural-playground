"use client";

import dynamic from "next/dynamic";
import { useReducer, useSyncExternalStore } from "react";
import { DimensionExplorer } from "./DimensionExplorer";
import {
  INITIAL_DIMENSION_STATE,
  INITIAL_LOOKUP_STATE,
  INITIAL_TABLE_STATE,
  dimensionReducer,
  lookupReducer,
  tableReducer,
} from "./lab-state";
import { LookupExplorer } from "./LookupExplorer";
import { SimilarityExplorer } from "./SimilarityExplorer";
import { INITIAL_SIMILARITY_STATE, similarityReducer } from "./similarity-state";
import { INITIAL_TESSERACT, initialVectorSpace, tesseractReducer, vectorSpaceReducer } from "./vector-space-state";

/** The 3D/4D explorers load only when opened, so the first tabs stay light. */
function LoadingExplorer() {
  return <p className="rounded-2xl bg-surface p-6 text-sm text-muted">Loading the explorer…</p>;
}
const VectorSpaceExplorer = dynamic(() => import("./VectorSpaceExplorer").then((m) => m.VectorSpaceExplorer), { loading: LoadingExplorer });
const TesseractExplorer = dynamic(() => import("./TesseractExplorer").then((m) => m.TesseractExplorer), { loading: LoadingExplorer });

/** The six explorers, in teaching order. */
const EXPLORERS = [
  { id: "lookup", label: "Embedding lookup", summary: "How a token ID selects a row of the embedding matrix." },
  { id: "matrix-size", label: "Matrix size", summary: "How vocabulary size and embedding dimension set the cost." },
  {
    id: "similarity",
    label: "Similarity (2D)",
    summary: "How the dot product, vector length and angle combine into cosine similarity.",
  },
  { id: "vectors-3d", label: "3D vectors", summary: "Several vectors in three dimensions: rotate the view, compare any pair." },
  { id: "vectors-4d", label: "4D vectors", summary: "Vectors with four coordinates: rotate in six planes and see how projection changes the picture." },
  { id: "tesseract", label: "Tesseract", summary: "A four-dimensional cube, rotated in 4D and projected onto your screen." },
] as const;

// The selected explorer lives in the URL hash (#matrix-size), so it can be linked and the back
// button works. No element uses an explorer ID as its id, so the page never jumps.
const subscribe = (onChange: () => void) => {
  window.addEventListener("hashchange", onChange);
  return () => window.removeEventListener("hashchange", onChange);
};
const readHash = () => decodeURIComponent(window.location.hash.slice(1));
const serverHash = () => "";

/**
 * The Embeddings lab: explorer tabs plus the state they share. All state lives here, so switching
 * explorers keeps each one as the learner left it; the math lives in lib/embeddings.
 */
export function EmbeddingsLab() {
  const hash = useSyncExternalStore(subscribe, readHash, serverHash);
  const current = EXPLORERS.find((explorer) => explorer.id === hash) ?? EXPLORERS[0];

  const [table, tableDispatch] = useReducer(tableReducer, INITIAL_TABLE_STATE);
  const [lookup, lookupDispatch] = useReducer(lookupReducer, INITIAL_LOOKUP_STATE);
  const [dimension, dimensionDispatch] = useReducer(dimensionReducer, INITIAL_DIMENSION_STATE);
  const [similarity, similarityDispatch] = useReducer(similarityReducer, INITIAL_SIMILARITY_STATE);
  const [space3, space3Dispatch] = useReducer(vectorSpaceReducer, 3, initialVectorSpace);
  const [space4, space4Dispatch] = useReducer(vectorSpaceReducer, 4, initialVectorSpace);
  const [tesseract, tesseractDispatch] = useReducer(tesseractReducer, INITIAL_TESSERACT);

  return (
    <div className="flex flex-col gap-6">
      <nav aria-label="Embedding explorers">
        <ul className="flex flex-wrap gap-2 rounded-2xl bg-surface p-2">
          {EXPLORERS.map((explorer) => {
            const active = explorer.id === current.id;
            return (
              <li key={explorer.id}>
                <a
                  href={`#${explorer.id}`}
                  aria-current={active ? "page" : undefined}
                  className={`block rounded-xl px-4 py-2 text-sm font-medium focus-visible:outline-2 focus-visible:outline-accent ${
                    active ? "bg-accent text-white" : "text-muted hover:bg-canvas hover:text-fg"
                  }`}
                >
                  {explorer.label}
                </a>
              </li>
            );
          })}
        </ul>
      </nav>

      <section aria-labelledby="explorer-heading" className="flex flex-col gap-4">
        <div className="flex flex-col gap-1">
          <h3 id="explorer-heading" className="text-lg font-semibold text-fg">
            {current.label}
          </h3>
          <p className="text-sm text-muted">{current.summary}</p>
        </div>
        {current.id === "lookup" && (
          <LookupExplorer table={table} tableDispatch={tableDispatch} lookup={lookup} lookupDispatch={lookupDispatch} />
        )}
        {current.id === "matrix-size" && (
          <DimensionExplorer state={dimension} dispatch={dimensionDispatch} baseTable={table.values} />
        )}
        {current.id === "similarity" && (
          <SimilarityExplorer state={similarity} dispatch={similarityDispatch} table={table.values} />
        )}
        {current.id === "vectors-3d" && <VectorSpaceExplorer state={space3} dispatch={space3Dispatch} />}
        {current.id === "vectors-4d" && <VectorSpaceExplorer state={space4} dispatch={space4Dispatch} />}
        {current.id === "tesseract" && <TesseractExplorer state={tesseract} dispatch={tesseractDispatch} />}
      </section>
    </div>
  );
}
