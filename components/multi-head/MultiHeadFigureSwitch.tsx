"use client";

import type { MultiHeadFigure } from "@/content/multi-head-attention/figure-types";
import * as architecture from "./figures/architecture";
import * as heads from "./figures/heads";
import * as mixing from "./figures/mixing";
import * as patterns from "./figures/patterns";
import * as tensors from "./figures/tensors";

/**
 * Picks the component for a Multi-Head Attention figure. This module and the figures it imports form
 * one lazily loaded chunk (see MultiHeadFigureView.tsx), downloaded only by the page that shows them.
 * The switch is exhaustive: a new figure kind without a case here is a type error.
 */
export function MultiHeadFigureSwitch({ figure }: { figure: MultiHeadFigure }) {
  switch (figure.kind) {
    case "hero":
      return <architecture.HeroFigure {...figure} />;
    case "architecture":
      return <architecture.ArchitectureFigure {...figure} />;
    case "oneVersusMany":
      return <patterns.OneVersusManyFigure {...figure} />;
    case "parallel":
      return <architecture.ParallelFigure {...figure} />;
    case "headHeatmaps":
      return <patterns.HeadHeatmapsFigure {...figure} />;
    case "arcs":
      return <patterns.ArcsFigure {...figure} />;
    case "dimensions":
      return <tensors.DimensionsFigure {...figure} />;
    case "shapeFlow":
      return <tensors.ShapeFlowFigure {...figure} />;
    case "headProjections":
      return <tensors.HeadProjectionsFigure {...figure} />;
    case "matmulSteps":
      return <tensors.MatmulStepsFigure {...figure} />;
    case "packedWeights":
      return <heads.PackedWeightsFigure {...figure} />;
    case "split":
      return <heads.SplitFigure {...figure} />;
    case "headPipeline":
      return <heads.HeadPipelineFigure {...figure} />;
    case "headSoftmax":
      return <patterns.HeadSoftmaxFigure {...figure} />;
    case "headCompare":
      return <patterns.HeadCompareFigure {...figure} />;
    case "concat":
      return <heads.ConcatFigure {...figure} />;
    case "mixing":
      return <mixing.MixingFigure {...figure} />;
    case "mixingCompare":
      return <mixing.MixingCompareFigure {...figure} />;
    case "masks":
      return <patterns.MasksFigure {...figure} />;
    case "positionPaths":
      return <architecture.PositionPathsFigure {...figure} />;
    case "rope":
      return <mixing.RopeFigure {...figure} />;
    case "parameters":
      return <mixing.ParametersFigure {...figure} />;
    case "cost":
      return <mixing.CostFigure {...figure} />;
    case "block":
      return <architecture.BlockFigure {...figure} />;
    case "kvSharing":
      return <architecture.KvSharingFigure {...figure} />;
  }
}
