# Visual audit: all eight modules

Audited 21 December 2026 on `feature/v1-final-polish`, against the visual-first standard in
[`module-experience-standard.md`](module-experience-standard.md). Supersedes the 19 December audit of
Modules 01–04. Changes on this branch are **not yet merged or deployed**.

## How it was measured

- **Figures:** `<figure>` elements in the prerendered Learn page (production build). This counts
  diagrams, interactive figures and captioned tables, so it is an upper bound on visualizations.
- **Questions:** knowledge-check questions (4 options each, counted from radio buttons).
- Experiment and Implement were reviewed in the browser at 1440, 834 and 390 px (screenshots in the
  local review gallery, not in the repository).

| Module | Learn figures (before → branch) | Questions (before → branch) | Experiment | Implement |
| --- | --- | --- | --- | --- |
| 01 Tokenization | 6 → **11** | 0 → **7** | Visual lab: 5 algorithm explorers + byte, vocabulary, efficiency tools | 12 lessons |
| 02 Embeddings | 26 | 0 → **7** | 6 explorers (2-D/3-D/4-D vectors, lookup, matrix size, similarity) | 7 lessons |
| 03 Positional Encoding | 30 | 8 | 6 explorers | 10 lessons |
| 04 Self-Attention | 41 | 18 | 6 explorers | 15 lessons |
| 05 Multi-Head Attention | 30 | 14 | 6 explorers | 12 lessons |
| 06 Transformer Blocks | 42 | 14 | 6 explorers | 12 lessons |
| 07 Transformer Architectures | 20 | 12 | 6 explorers | 10 lessons |
| 08 LLM Inference | 34 | 15 | 7 explorers | 12 lessons |

## Classification

**Retain** = effective as is. **Improve** = keep, but change. **Replace** = a better figure exists.
**Add** = missing.

### 01 Tokenization (largest gap; addressed on this branch)

- **Retain:** encoded-sentence token strip, text → IDs → vectors flow, tokenizer pipeline stepper,
  “three ways to split” table, special-token table.
- **Replace:** the static “first three BPE merges” table → **BPE training stepper** (pair counts
  weighted by word frequency, the chosen merge, corpus and vocabulary after each of 5 merges;
  Play / Back / Step / Reset). Computed by the new `bpeTrainingSteps`, which shares `trainBpe`'s tie
  rule and is tested to learn the same merges.
- **Add (done):** character / word / BPE / WordPiece **granularity** toggle with token counts
  (unknown tokens dashed); **vocabulary size versus sequence length** (0 → 102 merges: 33 → 6
  tokens); **UTF-8 bytes** per character with lead / continuation roles; **WordPiece longest match**
  stepper; **padding and attention mask** for a two-row batch; 7 knowledge-check questions; links to
  the Experiment and Implement lessons.
- **Remaining:** a Unigram lattice figure in Learn (the Experiment already has one).

### 02 Embeddings

- **Retain:** embedding matrix, lookup, 2-D vector plots, similarity table, input pipeline flow.
- **Add (done):** 7 knowledge-check questions (IDs are labels, V × d parameters, lookup = one-hot
  product, learned not designed, cosine versus dot product, no order before positions, static
  versus contextual).
- **Add (remaining):** an animated toy training run; static-versus-contextual vectors for one word
  in two sentences. Both can reuse the Experiment's tested state modules.

### 03 Positional Encoding

- **Retain:** sinusoidal heatmap, wave series, learned-table matrix, RoPE vectors, comparison tables.
- **Improve:** the shared `series` chart's SVG text is below 9 px at 390 px (pre-existing).
- **Add (remaining):** an interactive frequency-per-dimension figure and an animated RoPE offset
  figure (Module 05's RoPE drawing can be reused).

### 04 Self-Attention

- **Retain:** projections, scores, scaling and softmax, masks, contributions, token focus,
  attention maps. Values are computed by `lib/attention` and agree with the Experiment.
- **Add (remaining):** an interactive cost-over-n chart (Module 05's `cost` figure, one head).

### 05–08 Multi-Head Attention, Transformer Blocks, Transformer Architectures, LLM Inference

- **Retain:** all figures. They already meet the standard (computed data, steppers, toggles,
  semantic colours, reduced motion, 0 layout problems at three widths).
- **Improve (done in the stabilization pass):** LLM Inference wording on greedy decoding, low
  temperature, ties, suppression, KV cache and illustrative estimates.

### Cross-module (added on this branch)

- **Curriculum map** on `/learn`: raw text to generated token for a decoder-only model, with the
  repeated block drawn as a container (× N), multi-head attention shown as the form of the attention
  layer (not a later stage), absolute positions added before the blocks and RoPE inside attention,
  architecture choices and training versus inference as side panels, and links to every module. A
  Server Component: no client JavaScript.
- **Shared semantic colours** moved to `components/llm/tones.ts` so Server Components can use them.
- **Module artwork:** not generated; prompts and integration rules are in
  [`image-asset-requests.md`](image-asset-requests.md).
