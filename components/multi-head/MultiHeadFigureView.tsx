"use client";

import { lazy, Suspense } from "react";
import type { MultiHeadFigure } from "@/content/multi-head-attention/figure-types";

/**
 * Draws one Multi-Head Attention lesson figure. The shared lesson renderer imports this file, so it
 * is part of every lesson route's bundle (a route bundles every Client Component it could render).
 * It therefore holds only a React.lazy reference: the switch and all 25 figures are one separate
 * chunk that only the Multi-Head Attention page downloads. React.lazy (rather than next/dynamic)
 * adds no loader code to other modules' bundles, and Client Components behind it are still
 * prerendered on the server, so the page's HTML contains every figure.
 */
const MultiHeadFigureSwitch = lazy(() => import("./MultiHeadFigureSwitch").then((m) => ({ default: m.MultiHeadFigureSwitch })));

export function MultiHeadFigureView({ figure }: { figure: MultiHeadFigure }) {
  return (
    <Suspense fallback={null}>
      <MultiHeadFigureSwitch figure={figure} />
    </Suspense>
  );
}
