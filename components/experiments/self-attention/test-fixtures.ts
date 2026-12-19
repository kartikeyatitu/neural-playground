/** Inputs the Self-Attention Lab tests compare against. Not imported by application code. */
import { HEATMAP_KEY, HEATMAP_QUERY, VALUES_PRESETS } from "../../../content/experiments/self-attention/presets";

export const HEATMAP_DEFAULTS = {
  query: HEATMAP_QUERY,
  key: HEATMAP_KEY,
  value: VALUES_PRESETS[0]?.value ?? [],
};
