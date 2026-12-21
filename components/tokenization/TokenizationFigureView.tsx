"use client";

import { lazy, Suspense } from "react";
import type { TokenizationFigure } from "@/content/tokenization/figure-types";

/**
 * Draws one Tokenization lesson figure. Like the Multi-Head and LLM figure views, this holds only a
 * React.lazy reference, so the figures load as their own chunk on the Tokenization page alone and
 * are still prerendered on the server.
 */
const TokenizationFigureSwitch = lazy(() => import("./TokenizationFigureSwitch").then((m) => ({ default: m.TokenizationFigureSwitch })));

export function TokenizationFigureView({ figure }: { figure: TokenizationFigure }) {
  return (
    <Suspense fallback={null}>
      <TokenizationFigureSwitch figure={figure} />
    </Suspense>
  );
}
