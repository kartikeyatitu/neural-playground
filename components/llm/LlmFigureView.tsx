"use client";

import { lazy, Suspense } from "react";
import type { LlmFigure } from "@/content/llm/figure-types";

/**
 * Draws one figure of Modules 06–08. The shared lesson renderer imports this file, so it holds only
 * a React.lazy reference: the figure components load as one chunk, only on pages that show them,
 * and are still prerendered on the server (see components/multi-head/MultiHeadFigureView.tsx).
 */
const LlmFigureSwitch = lazy(() => import("./LlmFigureSwitch").then((m) => ({ default: m.LlmFigureSwitch })));

export function LlmFigureView({ figure }: { figure: LlmFigure }) {
  return (
    <Suspense fallback={null}>
      <LlmFigureSwitch figure={figure} />
    </Suspense>
  );
}
