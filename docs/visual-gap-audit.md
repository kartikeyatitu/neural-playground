# Visual-gap audit: Modules 01–04 Learn

This audit compares the four earlier Learn lessons with the visual-first learning standard in
[`module-experience-standard.md`](module-experience-standard.md). It records what exists and
proposes what to add. **Nothing in Modules 01–04 has been changed**; each proposal needs its own
approved change.

## How it was measured

Counted from the lesson source files (`content/lessons/<module>.ts`) on 19 Dec 2026. A
**visualization** is a block that draws data: `tokens`, `pipeline`, `flow`, `matrix`, `vectors`,
`heatmap`, `series`, and the attention figures `tensor`, `projection`, `matmul`, `softmax`,
`contributions`, `mask`, `attention` and `tokenFocus`. Prose, callouts, formulas, plain tables and
knowledge checks are not counted. **Interactive** means the reader can change what the figure
shows (only `attention` and `tokenFocus` today). No figure in Modules 01–04 animates.

## Summary

| Module | Sections | Visualizations | Per section | Interactive | Sections with none | Knowledge checks | Target (≈1.5 per section) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 01 Tokenization | 6 | 3 | 0.5 | 0 | 4 | 0 | ≈ 9 |
| 02 Embeddings | 12 | 8 | 0.7 | 0 | 5 | 0 | ≈ 18 |
| 03 Positional Encoding | 14 | 9 | 0.6 | 0 | 7 | 5 | ≈ 21 |
| 04 Self-Attention | 15 | 22 | 1.5 | 4 | 2 | 15 | ≈ 22 (met) |
| 05 Multi-Head Attention (reference) | 14 | 24 | 1.7 | 19 | 0 | 14 | — |

Every module already has a working **Experiment** lab with richer interaction than its lesson.
Several proposals below are therefore cheapest as a small, read-only figure that reuses an
existing explorer's pure state module, not a new implementation.

## 01 Tokenization: largest gap

Sections without a visualization: `why-tokenization`, `vocabulary`, `special-tokens`,
`byte-pair-encoding`.

| Priority | Section | Proposed visualization | Teaches |
| --- | --- | --- | --- |
| High | byte-pair-encoding | Step-through BPE merges on a small corpus (play / step / reset): pair counts, the chosen merge, the corpus after it | How merges are learned, one at a time |
| High | vocabulary | Vocabulary-size slider: the same sentence tokenized with 3 vocabulary sizes, token count shown | The size / length trade-off |
| Medium | special-tokens | Annotated token strip with special tokens highlighted (BOS, EOS, PAD) and their IDs | Where special tokens sit and why |
| Medium | why-tokenization | Character vs word vs subword split of one sentence, side by side, with counts | Why subwords are the compromise |
| Low | all | Knowledge checks (none today) | — |

## 02 Embeddings

Sections without a visualization: `what-a-vector-represents`, `initialisation`, `training`,
`static-versus-contextual`, `limitations`.

| Priority | Section | Proposed visualization | Teaches |
| --- | --- | --- | --- |
| High | training | Animated 2-D embedding points moving over training steps on a toy objective (play / step) | Vectors are learned, not designed |
| High | static-versus-contextual | The same word's static vector vs its contextual vectors in two sentences | What changes after attention |
| Medium | embedding-lookup | Make the existing matrix interactive: choose a token ID, highlight its row | Lookup is row selection |
| Medium | similarity | Interactive angle: drag or choose two vectors, show the cosine live | Cosine similarity |
| Medium | initialisation | Histogram of initial values for two initialisation scales | Why scale matters |
| Low | what-a-vector-represents, limitations | Small annotated diagrams | — |
| Low | all | Knowledge checks (none today) | — |

## 03 Positional Encoding

Sections without a visualization: `why-position`, `without-position`, `absolute-versus-relative`,
`frequencies`, `rope-attention`, `comparison`, `misconceptions`.

| Priority | Section | Proposed visualization | Teaches |
| --- | --- | --- | --- |
| High | without-position | Two orders of the same tokens, outputs moving with the inputs (animated swap) | Permutation equivariance without masks or positions |
| High | rope-attention | Animated query/key rotation with the score shown as the offset changes; the rotation itself is already built for Module 05's RoPE figure | Scores depend on the offset only |
| High | frequencies | Interactive wave per dimension: choose a dimension, see its sine and wavelength | Fast vs slow dimensions |
| Medium | absolute-versus-relative | Side-by-side diagram: absolute vector added vs relative offset in the score | The two families |
| Medium | comparison | Interactive table / chart: learned vs sinusoidal vs RoPE on the same tokens | Choosing a method |
| Medium | visualizing | Make the heatmap's row and column selectable | Reading the matrix |
| Low | why-position, misconceptions | Small diagrams | — |

## 04 Self-Attention: close to the standard

Sections without a visualization: `query-key-value`, `complexity`. It already meets the count
target; the gaps are interaction and motion.

| Priority | Section | Proposed visualization | Teaches |
| --- | --- | --- | --- |
| High | complexity | Interactive cost chart over n (the Module 05 `cost` figure, single-head) | Linear vs quadratic terms |
| Medium | query-key-value | Analogy diagram: one token's query compared with every key, values flowing back | The roles of Q, K and V |
| Medium | matrix-multiplication | Step-through of one entry (the Module 05 `matmulSteps` figure) | A product is many dot products |
| Medium | attention-pipeline | Play / step through the pipeline stages (the Module 05 `headPipeline` figure, one head) | The order of the steps |
| Low | causal-masking, padding-masking | One shared mask toggle instead of separate static figures | Masks compose |

## Shared work that would serve every module

1. **Move the reusable Module 05 pieces to a shared folder** (`usePlayer`, `PlayerControls`,
   `ToggleGroup`, `GroupedTensor`, `WeightGrid`, the colour palette), so Modules 01–04 can use them
   without importing from `components/multi-head`.
2. **Read-only lesson figures over existing explorer state.** The Experiment labs already hold
   tested pure state modules; a lesson figure can render a fixed preset of them.
3. **Knowledge checks for Modules 01 and 02**, which have none.

Suggested order: Tokenization (largest gap) → Positional Encoding → Embeddings → Self-Attention.
