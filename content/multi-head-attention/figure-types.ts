/**
 * Data for the Multi-Head Attention lesson's figures. Like every lesson block, a figure is plain
 * data: the lesson computes it with lib/attention (and the tested helpers in derived.ts), and
 * components/multi-head only draws it. Matrix figures reuse TensorData (name, labels, values).
 *
 * Notation in captions and labels: `_x` marks a subscript and `^x` a superscript (Q_i, d_k, W^O);
 * the figures render them with MathText.
 */
import type { TensorData } from "../lessons/types";

type Matrix = readonly (readonly number[])[];

/** One stage of an animated walkthrough: a short label and what happens in it. */
export interface FigureStage {
  label: string;
  detail: string;
}

/** One head's full attention, as the comparison figures need it. */
export interface HeadAttentionData {
  /** Scaled scores S_i × scale, [n, n]. */
  scaledScores: Matrix;
  /** Softmax weights A_i, [n, n]. */
  weights: Matrix;
  /** e^(s − row max) for each scaled score: the softmax numerators (from softmaxWorking). */
  exponentials: Matrix;
  /** Entropy of each weight row, in bits (0 = all weight on one key). */
  entropy: readonly number[];
  /** The multiplier applied to the raw scores (1/√d_k by default). */
  scale: number;
}

/** Everything one head computes, for the parallel-pipeline figure. */
export interface HeadPipelineData {
  query: Matrix;
  key: Matrix;
  value: Matrix;
  /** Scaled scores, [n, n]. */
  scores: Matrix;
  weights: Matrix;
  output: Matrix;
}

/** RoPE for one head: a fixed query and key vector, rotated for every position. */
export interface RopeHeadData {
  /** e.g. "Q_1[t₀]". */
  queryName: string;
  /** e.g. "K_1[t₁]". */
  keyName: string;
  query: readonly number[];
  key: readonly number[];
  /** rotatedQueries[m] = the query rotated for position m. */
  rotatedQueries: Matrix;
  rotatedKeys: Matrix;
  /** scores[m][n] = rotatedQueries[m] · rotatedKeys[n] (unscaled dot product). */
  scores: Matrix;
  /** The dot product before any rotation. */
  unrotatedScore: number;
  /** pairAngles[m][n][p] = signed angle from the query's pair p (at position m) to the key's pair p (at position n). */
  pairAngles: readonly (readonly (readonly number[])[])[];
}

export type MultiHeadFigure =
  /** Compact opening picture: the same tokens, h heads with their real weights, joined by W^O. */
  | { kind: "hero"; caption: string; tokens: readonly string[]; heads: readonly Matrix[]; note?: string }
  /** Static diagram: one attention head next to h heads that run in parallel. */
  | { kind: "architecture"; caption: string; heads: number; note?: string }
  /** The same weights run as one wide head and as h narrow heads: scores add, softmaxes stay separate. */
  | {
      kind: "oneVersusMany";
      caption: string;
      tokens: readonly string[];
      /** The wide head's raw scores S (one head, d_k = d_model). */
      singleScores: Matrix;
      singleScale: number;
      single: Matrix;
      /** Each narrow head's raw scores S_i. */
      headScores: readonly Matrix[];
      headScale: number;
      heads: readonly Matrix[];
      note?: string;
    }
  /** Animated: every head's real tensors at each stage, then the outputs flowing into Concat and W^O. */
  | {
      kind: "parallel";
      caption: string;
      tokens: readonly string[];
      heads: readonly HeadPipelineData[];
      concatenated: Matrix;
      output: Matrix;
      stages: readonly FigureStage[];
      note?: string;
    }
  /** Each head's attention heatmap side by side, with a shared query selection. */
  | { kind: "headHeatmaps"; caption: string; tokens: readonly string[]; heads: readonly HeadAttentionData[]; note?: string }
  /** Token-to-token connections drawn as arcs whose thickness is the attention weight, per head. */
  | { kind: "arcs"; caption: string; tokens: readonly string[]; heads: readonly HeadAttentionData[]; note?: string }
  /** Interactive: choose d_model and h; the library decides d_k and d_v or explains why it cannot. */
  | { kind: "dimensions"; caption: string; modelSizes: readonly number[]; headCounts: readonly number[]; sequenceLength: number; note?: string }
  /** Every tensor drawn to scale (one square per number), each dimension in its own colour. */
  | { kind: "shapeFlow"; caption: string; sequenceLength: number; dModel: number; heads: number; dK: number; dV: number; note?: string }
  /** One token's vector flowing through one head's Wq_i, Wk_i, Wv_i; the full matrices on request. */
  | {
      kind: "headProjections";
      caption: string;
      input: TensorData;
      heads: readonly { wq: TensorData; wk: TensorData; wv: TensorData; query: TensorData; key: TensorData; value: TensorData }[];
      note?: string;
    }
  /** Step through one entry of a matrix product, one multiplication at a time. */
  | {
      kind: "matmulSteps";
      caption: string;
      left: TensorData;
      right: TensorData;
      result: TensorData;
      /** terms[i][j][k] = left[i][k] · right[k][j]; their sum is result[i][j]. */
      terms: readonly (readonly (readonly number[])[])[];
      /** partialSums[i][j][k] = terms[i][j][0] + … + terms[i][j][k]. */
      partialSums: readonly (readonly (readonly number[])[])[];
      /** The entry selected when the figure first appears, [row, column]. */
      initialCell?: readonly [number, number];
      note?: string;
    }
  /** A packed weight matrix with each head's block of columns marked. */
  | {
      kind: "packedWeights";
      caption: string;
      weight: TensorData;
      heads: number;
      /** What the weight produces, e.g. "K": head i's columns produce K_i. */
      outputName: string;
      note?: string;
    }
  /** Animated: a packed [n, h·d] matrix whose column blocks move apart into h matrices of [n, d]. */
  | { kind: "split"; caption: string; packed: TensorData; parts: readonly TensorData[]; note?: string }
  /** Step through one head's attention: scores, scaled scores, weights, output. */
  | { kind: "headPipeline"; caption: string; heads: readonly { stages: readonly { label: string; detail: string; tensor: TensorData }[] }[]; note?: string }
  /** One query's softmax in every head: scaled scores and the weights they become. */
  | { kind: "headSoftmax"; caption: string; tokens: readonly string[]; heads: readonly HeadAttentionData[]; note?: string }
  /** Compare two heads: how focused each query's weights are, and where the heads differ. */
  | {
      kind: "headCompare";
      caption: string;
      tokens: readonly string[];
      heads: readonly HeadAttentionData[];
      /** |A_1 − A_2| for each query and key. */
      difference: Matrix;
      /** log2(n): the entropy of uniform weights. */
      maxEntropy: number;
      note?: string;
    }
  /** Animated: head outputs moving together to form Concat(head_1 … head_h). */
  | { kind: "concat"; caption: string; parts: readonly TensorData[]; result: TensorData; note?: string }
  /** How W^O mixes concatenated features: choose a token and an output feature to see every term. */
  | {
      kind: "mixing";
      caption: string;
      concatenated: TensorData;
      wo: TensorData;
      output: TensorData;
      /** terms[i][j][r] = concatenated[i][r] · W^O[r][j]. */
      terms: readonly (readonly (readonly number[])[])[];
      dV: number;
      note?: string;
    }
  /** Feature contributions by head, before and after the output projection. */
  | {
      kind: "mixingCompare";
      caption: string;
      tokens: readonly string[];
      concatenated: TensorData;
      output: TensorData;
      /** contributions[i][j][h] = head h's share of output feature j for token i (they sum to the output). */
      contributions: readonly (readonly (readonly number[])[])[];
      dV: number;
      note?: string;
    }
  /** One mask, shared by every head: choose none, causal, padding or both. */
  | {
      kind: "masks";
      caption: string;
      tokens: readonly string[];
      variants: readonly {
        label: string;
        allowed: readonly (readonly boolean[])[];
        heads: readonly Matrix[];
        fullyMaskedRows: readonly boolean[];
        /** True when every head's weights are equal in this variant (computed, so the figure can say it is a coincidence). */
        identicalAcrossHeads: boolean;
        /** Shown under the variant, e.g. to explain that identical heads are a coincidence of the example. */
        remark?: string;
      }[];
      note?: string;
    }
  /** Branching diagram: additive positions once before projection; RoPE rotating Q_i and K_i per head; V_i bypassing. */
  | { kind: "positionPaths"; caption: string; heads: number; note?: string }
  /** Interactive: a query and a key rotated for their positions; a common shift keeps their dot product. */
  | {
      kind: "rope";
      caption: string;
      heads: readonly RopeHeadData[];
      positions: number;
      /** angles[position][pair] in radians (the same for every head of width d_k). */
      angles: Matrix;
      queryToken: string;
      keyToken: string;
      note?: string;
    }
  /** Parameters and attention-matrix entries for several head counts at one d_model. */
  | {
      kind: "parameters";
      caption: string;
      dModel: number;
      sequenceLength: number;
      rows: readonly { heads: number; dK: number; parameters: number; multiplications: number; attentionEntries: number }[];
      note?: string;
    }
  /** Interactive: how multiplications and attention-matrix memory grow with sequence length. */
  | {
      kind: "cost";
      caption: string;
      dModel: number;
      heads: number;
      rows: readonly { sequenceLength: number; projection: number; attention: number; output: number; total: number; attentionEntries: number; attentionBytes: number }[];
      bytesPerNumber: number;
      note?: string;
    }
  /** A Transformer block (Pre-LN or Post-LN) with residual paths into additions, and a zoom into multi-head attention. */
  | { kind: "block"; caption: string; heads: number; note?: string }
  /** Interactive: multi-head, grouped-query and multi-query attention and the key/value cache each needs. */
  | {
      kind: "kvSharing";
      caption: string;
      queryHeads: number;
      dK: number;
      options: readonly { kvHeads: number; label: string; cacheValuesPerToken: number }[];
      note?: string;
    };

export type MultiHeadFigureKind = MultiHeadFigure["kind"];
