# Neural Playground: product and technical report

As of 21 December 2026. Live at https://neural-playground-self.vercel.app; the live site reflects `main`.
Repository: `kartikeyatitu/neural-playground` (private). Ten pull requests merged into `main`.
**V1 is complete and released:** all 8 modules and all 24 Learn, Experiment and Implement experiences are live
(PR #9, merge commit `6a8a2af`). A final stabilization and polish pass (PR #10, merge commit `8dfd993`, live)
corrects inference sampling edge cases and lesson wording, and adds Tokenization figures, knowledge checks
and a curriculum map; see the quality status.

**Phase 02, Milestone 01 (22 December 2026, branch `feature/prompt-engineering-foundation` from `69260df`,
not yet merged or deployed):** curriculum groups for five phases, and the first two Prompt Engineering
modules, Prompt Fundamentals and Messages and Roles, each with Learn, Experiment and Implement. Details,
source references and verification: `docs/phase-02-milestone-01-report.md`.

This report gives an AI assistant or a new collaborator enough context to plan and build the next modules.

---

## 1. Product

### What it is
An interactive learning platform that teaches how large language models and Transformers work, and then how to engineer applications with them. It starts from raw text and builds up to the model, then moves on to prompts, retrieval and agents. Learners read, manipulate and implement each idea. No account, no backend: everything runs in the browser.

### Roadmap: five curriculum groups
The registry (`content/modules.ts`) groups modules into phases. Built modules have routes; planned topics are plain titles shown as "upcoming" and are never linked.

| Phase | Group | Status |
|---|---|---|
| 01 | LLM Fundamentals | 8 modules, complete and live |
| 02 | Prompt Engineering | Prompt Fundamentals and Messages and Roles built (Milestone 01); Prompting Techniques (Milestone 02); 9 topics upcoming: Context Engineering, Model Parameters, Structured Outputs, Prompt Templates, Prompt Chaining, Model Comparison, Evaluations, Prompt Versioning and Optimization, Security and Reliability |
| 03 | RAG and Retrieval | Upcoming: document processing, chunking, embeddings and vector databases, semantic search, hybrid retrieval, reranking, RAG pipelines, Graph RAG |
| 04 | Agentic AI and MCP | Upcoming: tool calling, agent execution loops, workflow orchestration, MCP, multi-agent systems, agent memory, human-in-the-loop workflows |
| 05 | Practical AI Projects | Upcoming: resume parser, support ticket classifier, AI SQL generator, AI schema mapper, OpenAPI specification generator, AI code reviewer |

### Structure: modules × 3 experiences
Each module has three tabs:

| Experience | Purpose |
|---|---|
| **Learn** | A written lesson with diagrams, worked examples, formulas, misconception callouts and a summary |
| **Experiment** | Interactive visual labs where the learner changes inputs and sees the maths respond |
| **Implement** | A TypeScript course: read the real source code, run it on your own inputs, run tests, and pick the correct implementation in exercises |

| # | Module | Learn | Experiment | Implement |
|---|---|---|---|---|
| 1 | Tokenization | Full lesson | ✅ Live | ✅ Live (12 lessons) |
| 2 | Embeddings | Full lesson (12 sections) | ✅ Live (6 explorers) | ✅ Live (7 lessons + intro) |
| 3 | Positional Encoding | Full lesson (14 sections) | ✅ Live (6 explorers) | ✅ Live (10 lessons + intro) |
| 4 | Self-Attention | Full lesson (15 sections, 5 chapters) | ✅ Live (6 explorers) | ✅ Live (15 lessons in 5 chapters + intro) |
| 5 | Multi-Head Attention | Full lesson (14 sections, 4 chapters, 25 figures) | ✅ Live (6 explorers) | ✅ Live (12 lessons in 5 chapters + intro) |
| 6 | Transformer Blocks | Full lesson (14 sections, 4 chapters, 22 figures) | ✅ Live (6 explorers) | ✅ Live (12 lessons in 5 chapters + intro) |
| 7 | Transformer Architectures | Full lesson (12 sections, 4 chapters, 15 figures) | ✅ Live (6 explorers) | ✅ Live (10 lessons in 4 chapters + intro) |
| 8 | LLM Inference | Full lesson (15 sections, 4 chapters, 22 figures) | ✅ Live (7 explorers) | ✅ Live (12 lessons in 4 chapters + intro) |

| P2·1 | Prompt Fundamentals | Full lesson (15 sections, 3 chapters) | Prompt Builder and ablation (branch) | 6 guided lessons + intro (branch) |
| P2·2 | Messages and Roles | Full lesson (12 sections, 3 chapters) | Message Builder (branch) | 6 guided lessons + intro (branch) |
| P2·3 | Prompting Techniques | Full lesson (31 sections, 6 chapters, 24 figures) | ✅ Live (8 explorers) | ✅ Live (14 guided lessons + intro, 7 runners) |

All 24 Phase 01 experiences (8 modules × 3) are live. The 6 Phase 02 experiences exist on the feature branch only.

The rest of the site:
- The dashboard features four modules and summarises the five curriculum groups.
- `/learn` lists every group: its built modules as cards and its upcoming topics as unlinked chips.
- The sidebar groups modules by curriculum group in native `<details>` disclosures.
- Each module page shows its prerequisites and previous/next navigation, plus "next steps" links between experiences.
- `docs/module-experience-standard.md` defines what every module must provide.

### Module 1: Tokenization (complete, live)

**Learn.** Six sections:
- Why language models need tokenization
- Text, tokens and token IDs
- How a vocabulary works
- Special tokens
- BPE
- Text to IDs end to end

**Experiment (Tokenization Visual Lab).**
- **Algorithms.** The learner types text and tokenizes it with six algorithms:
  - BPE from characters
  - Byte-level BPE
  - WordPiece
  - Unigram
  - Word-level
  - Character-level
- **Algorithm explorers.** One per algorithm. For example, BPE shows each merge step, and WordPiece shows the greedy longest-match search.
- **Inspection.** A token inspector, a pipeline explorer, a byte explorer (UTF-8), a vocabulary explorer, and a token-efficiency comparison across algorithms.
- **Run button.** It stays enabled and reports "Ran X: N tokens".

**Implement (Tokenization Implementation Lab).** Twelve lessons:
- Fundamentals
- Vocabulary representation
- Encode and decode
- Character-level and word-level tokenization
- BPE training and merges
- BPE encoding
- Byte-level BPE
- WordPiece
- Unigram
- Special tokens
- Unit testing and edge cases

Each lesson shows the real source, a runner for the learner's own input, and test cases.

### Module 2: Embeddings (complete, live)

**Learn.** Twelve sections, from "Why embeddings are necessary" to "Limitations and common misconceptions":
- Matrix and lookup diagrams, and 2D vector plots.
- Formulas for dot product, cosine similarity, and scaled dot products (q · k / √d).
- Misconception callouts in most sections.
- 14 "Try it yourself" links into the matching Experiment explorers and Implement lessons.

**Experiment.** Six explorers on tabs:
1. **Lookup:** text → token IDs → rows of the embedding table, plus the one-hot equivalence.
2. **Matrix size:** vocabulary × dimension, and the parameter count.
3. **2D similarity:** drag vectors and watch dot product, magnitudes, cosine and the angle. Shows the projection of A onto B.
4. **3D vectors:** a rotatable 3D view, comparing the *true angle* with the *angle in the picture*. For example, the "hidden" preset shows 0° in the XZ view against a true 29.7°.
5. **4D vectors:** 4D rotations in six planes, projected to 3D and then to 2D. The "same shadow" preset shows 0° in the picture against a true 50.8°.
6. **Tesseract:** an animated 4D hypercube (16 vertices, 32 edges), with true and drawn edge lengths. It respects the reduced-motion setting.

The 3D, 4D and tesseract explorers load lazily, only when their tab is opened.

**Implement.** Lesson 0 ("How this lab works") followed by seven lessons:

| # | Lesson | What it covers |
|---|---|---|
| 1 | Vectors | Dimension, dot product, magnitude. The exercise assembles a function line by line. |
| 2 | The embedding matrix | V × d, initialisation, row access |
| 3 | Embedding lookup | Text → IDs → rows; one-hot equivalence |
| 4 | Similarity | Cosine similarity, normalising, nearest neighbours |
| 5 | Training | Loss, gradient, updating one row |
| 6 | Positional information | X = E + P |
| 7 | The complete pipeline | Text to Transformer input |

Lessons 2–7 share one layout:
- objectives
- the idea
- a worked example computed by the real code
- the TypeScript source
- a runner for the learner's own input
- reference tests
- an exercise: three real implementations, where only one passes the tests
- a knowledge-check quiz

Completed lessons get a ✓ for the current visit. Progress is not saved.

### Module 3: Positional Encoding (complete, live)

**Learn.** Fourteen sections, each with misconception callouts and knowledge checks:
- why Transformers need position, and what happens without it (permutation equivariance)
- where position enters the architecture; absolute versus relative position
- sinusoidal encoding, frequencies and wavelengths, and a heatmap of the values
- learned position embeddings
- RoPE, its rotation mathematics, and its effect on attention scores
- a comparison of methods, common misconceptions, and the complete pipeline

"Try it yourself" links appear only when their target experience is available (`isHrefAvailable`).

**Experiment.** Six explorers on tabs:
1. **Sequence order:** the same tokens in two orders, with and without position vectors.
2. **Sinusoidal matrix:** the full table, plus the working behind any value.
3. **Frequencies:** each pair's frequency and wavelength.
4. **Learned table:** lookup, addition, and the length limit.
5. **RoPE:** rotate a query and a key; the score depends only on the offset.
6. **Compare methods:** learned, sinusoidal and RoPE on the same two tokens.

**Implement.** An introduction followed by ten lessons, in the Embeddings layout. Each lesson has: objectives, the idea, a formula, a computed worked example, the real source, explained key lines, a runner, reference tests, an exercise, and a knowledge check.

| # | Lesson | What it covers |
|---|---|---|
| 1 | Position vectors | Indices from 0; a vector must have exactly d_model numbers |
| 2 | Sinusoidal encoding | Frequency, angle, sine and cosine; odd d_model |
| 3 | The encoding matrix | L × d_model; row and cell lookup |
| 4 | Adding positions | X = E + PE for a sequence |
| 5 | Learned positions | Table lookup; one illustrative update step; the maximum length |
| 6 | 2D rotation | The rotation matrix and its properties |
| 7 | RoPE | Pairs, the frequency schedule, base, interleaved versus split-half |
| 8 | RoPE on queries and keys | Rotated q and k; scores before and after; √d_k scaling; values not rotated |
| 9 | Relative position | Common-shift invariance of one score; relative floating-point tolerance; what it does not prove |
| 10 | The complete pipeline | Token → ID → embedding → position → Q, K → RoPE → score matrix, for all four choices |

Maths lives in `lib/positional/`:
- `sinusoidal.ts`, `learned.ts`, `rope.ts`, `vectors.ts` and `pipeline.ts`
- typed `PositionalError` problems for every invalid input
- RoPE pairs neighbouring coordinates by default, and supports split-half as an option

Course logic (tests, runners and exercises) lives in `lib/positional-course/`. The runner, test-list and exercise screens are shared with Embeddings: `components/implement/shared/` and `lib/course/`.

### Module 4: Self-Attention (complete, live)

Self-attention lets every token build a new vector from the whole sequence. One head, one sequence:

```
X [n × d_model] → Q = X·Wq, K = X·Wk [n × dₖ], V = X·Wv [n × dᵥ]
  → S = Q·Kᵀ [n × n] → × scale (default 1/√dₖ) → + M (0 allowed, −∞ blocked)
  → A = softmax of each row (over the keys) → O = A·V [n × dᵥ]
```

**One library, three experiences.** Every number in Learn, Experiment and Implement comes from `lib/attention/`. Only the inputs of the worked example (X, Wq, Wk, Wv: n = 3, d_model = 3, dₖ = 4, dᵥ = 2, hand-made) are stored, in `content/self-attention/example-data.ts`. Tests compare them with values worked out by hand.

**Learn.** 15 sections in 5 chapters: foundations (attention, why Transformers need it, Q/K/V, projections), attention mathematics (matrix multiplication, QKᵀ, √dₖ scaling, softmax, heatmaps), computing attention (weighted values, the full pipeline), masking and position (causal, padding, positions), and Transformer context (cost, FlashAttention, KV cache). It has 13 original diagrams; two are interactive (a heatmap where you pick the query, and an illustrative “it” sentence pair). It says explicitly that attention weights are not a full explanation of model behaviour (Jain & Wallace 2019; Wiegreffe & Pinter 2019).

**Experiment.** Six explorers, one per URL hash (`#projections`, `#scores`, `#softmax`, `#heatmap`, `#masks`, `#pipeline`):
1. **Q/K/V projections:** edit X, Wq, Wk, Wv (and optional biases); every cell's arithmetic.
2. **Attention scores:** edit Q and K; S = QKᵀ with any cell explained; symmetric or not.
3. **Scaling and softmax:** dₖ or a custom multiplier; every softmax step; naive overflow; order kept.
4. **Heatmap and output:** pick a query, edit V; contributions wⱼ·vⱼ and the output, inside the values' range.
5. **Causal and padding masks:** lengths 1–8; four masks side by side; a fully masked row and its flag.
6. **Complete pipeline:** no position, learned, sinusoidal or RoPE; causal and padding; every matrix.

State lives in pure reducers with a `view` function per explorer (`components/experiments/self-attention/*-state.ts`, tested); components only render.

**Implement.** An introduction and 15 lessons in 5 chapters, with the same exercise and test architecture as Modules 2–3:

| Chapter | Lessons |
|---|---|
| Mathematical foundations | data types · transpose · matrix multiplication · linear projection |
| Constructing Q, K and V | Q/K/V · attention scores · scaling |
| Softmax and masking | stable softmax · causal masks · padding masks |
| Aggregation and complete attention | weighted sum · scaled dot-product attention · self-attention |
| Positions and engineering quality | positional integration · edge cases, testing and cost |

Each lesson: objectives, the idea, shapes, a worked example computed by the library, a “find the correct implementation” exercise (shown before the reference code), the library's own source, key lines, a runner, reference tests, common mistakes and a knowledge check. Course logic is in `lib/attention-course/`.

**Library (`lib/attention/`).** `matrix` (transpose, multiply), `projection`, `scores` (QKᵀ, scale), `softmax` (stable, with every step), `masks`, `aggregation`, `scaled-dot-product`, `self-attention` (plus positions), `complexity`, `validate`, `limits`, `errors`.
- `scaledDotProductAttention(Q, K, V, options)` takes Q, K, V as given (n_q may differ from n_k, the shape of cross-attention). `selfAttention(X, weights, options)` builds Q, K, V from the same X and calls it.
- **Masks:** `true` = may attend (as PyTorch's `scaled_dot_product_attention`; the opposite of `nn.MultiheadAttention`'s `attn_mask` and `key_padding_mask`). Several masks combine with AND.
- **Fully masked rows:** softmax would be 0/0. Standalone `softmax` refuses an all −∞ row; attention gives the row zero weights and a zero output and sets `fullyMaskedRows[i]`. NaN never reaches an output.
- **Positions, applied once:** one `PositionOption`. Learned and sinusoidal vectors are added to X before the projections; RoPE rotates Q and K after them (dₖ must be even) and never V.
- **Validation:** inputs must be finite; −∞ appears only where the mask puts it. Typed `AttentionError` problems for every refusal.
- **Limits** (of this educational library, not of Transformers): 512 positions, 1024 columns, 2²¹ entries, checked before allocation.
- **Cost:** `attentionCost` returns simplified multiplication counts (projections n·d_model·(2dₖ+dᵥ), scores n²·dₖ, aggregation n²·dᵥ, matrix n² entries), not runtime FLOPs or memory.

**Simplified on purpose.** One head, one sequence, plain arrays of 64-bit numbers. Hand-made weights, nothing trained. No dropout, batching, fused kernels or reduced precision. FlashAttention and the KV cache are explained, not implemented.

### Module 5: Multi-Head Attention (complete, live)

h attention heads run side by side on the same X, each with its own projections; their outputs are joined and mixed:

```
X [n × d_model] (+ positions once, if additive)
  → packed Q = X·Wq, K = X·Wk [n × h·dₖ], V = X·Wv [n × h·dᵥ]      one product each
  → splitHeads → h × (Qᵢ, Kᵢ [n × dₖ], Vᵢ [n × dᵥ])                columns only, no arithmetic
  → RoPE on Qᵢ, Kᵢ per head (if chosen) → scaledDotProductAttention per head, same mask
  → concatenateHeads [n × h·dᵥ] → · Wᴼ (+ b_O) → [n × d_model]
```

**One library, three experiences.** Every number comes from `lib/attention/multi-head.ts` (`resolveMultiHeadConfig`, `validateMultiHeadConfig`, `splitHeads`, `concatenateHeads`, `headWeights`, `assertMultiHeadWeights`, `multiHeadAttention`) and `multi-head-cost.ts` (`multiHeadAttentionCost`, `multiHeadParameterCount`, `multiHeadMemoryEstimate`). The multi-head layer reuses the tested single-head functions; it repeats none of their maths. Only the worked example's inputs are stored (`content/multi-head-attention/example-data.ts`: n = 3, d_model = 8, h = 2, hand-made 0/±1 weights).

**Learn.** 14 sections in 4 chapters with 25 original figures (`components/multi-head/`), including a compact hero, animated split and concatenation with real column blocks, real per-head tensors, a RoPE query/key figure with shift invariance, a Pre-LN/Post-LN block diagram with residual paths, and a cost growth chart. Every section that has a lab or course lesson links to it.

**Experiment.** Six explorers (`#shapes`, `#projections`, `#head`, `#compare`, `#output`, `#pipeline`):
1. **Configuration and shapes:** n, B, d_model, h, standard or explicit dₖ/dᵥ; every batched tensor shape drawn to a log scale; parameters, multiplications and memory; clear errors (e.g. 10 / 3 heads) and a note when a configuration is countable but too large for the browser library.
2. **Projections and splitting:** editable X and packed Wq/Wk/Wv; the selected cell's row, column, factors and running sum; animated splitting; each head computed separately, with the largest difference to the packed route (always 0).
3. **One head, step by step:** head, query, causal/padding/combined masks; a stage player (Q/K/V → scores → scale → mask → softmax → weights → weighted values → output) with heatmaps, arcs and the softmax working; the fully masked policy.
4. **Comparing heads:** up to 8 tokens and 4 heads; heatmaps, arcs and bars for every head; entropy against log₂(allowed keys); a pairwise difference matrix. Synthetic weights are labelled, and no head is given a role.
5. **Concatenation and Wᴼ:** animated concatenation next to an average (shown only as a contrast); editable Wᴼ and b_O; every term and each head's signed share of every output feature; a fully masked query whose output is exactly b_O.
6. **Complete layer:** editable embeddings, 1/2/4/8 heads, three weight sources, three Wᴼ, optional b_O, none/sinusoidal/learned/RoPE, masks; one lane per head and a stage inspector that keeps the configuration; costs. RoPE with dₖ = 1 is refused with the library's reason.

Deterministic synthetic values come from a seeded generator (`syntheticMatrix`), tested for reproducibility. State lives in pure reducers with tested `view` functions (`components/experiments/multi-head-attention/*-state.ts`).

**Implement.** An introduction and 12 lessons in 5 chapters (foundations · projections and attention · masks and positions · combining heads · engineering and verification). Each lesson has: objectives, the idea, the connection to Learn and Experiment, equations, shapes, an implementation diagram of the layer with the lesson's stages highlighted, a worked example computed by the library, a **code trace** (the real source with the running line highlighted beside the matrices, slices and loop iterations it touches, step by step), a “find the correct implementation” exercise, the library's source, a line-by-line walkthrough, the JavaScript/TypeScript concepts used and why, time/auxiliary/total space, a runner, reference tests, mistakes with consequences, and a four-question check. Course logic is in `lib/multi-head-course/`; snippets are generated from the source and drift-tested.

**Simplified on purpose.** One sequence at a time in the library (batches only in the counts), plain 64-bit arrays, hand-made or seeded weights, nothing trained. MQA and GQA are explained in Learn, not implemented.

### Shared infrastructure for Modules 6–8

- **One figure kit.** `content/llm/figure-types.ts` defines eight figure kinds used by all three modules: `stages`, `vectors`, `curves`, `diagram`, `masks`, `distribution`, `generation`, `bars`. Lessons add them with the `llm` lesson block. `components/llm/LlmFigureView.tsx` loads `LlmFigureSwitch.tsx` through `React.lazy`, so other modules' pages ship no figure code. One colour role per idea (`Tone`: input, attention, ffn, norm, residual, output, logits, cache, muted).
- **One traced-course layout.** `TracedLessonContent` (in `content/implement/types.ts`) and `components/implement/shared/TracedLesson.tsx`, `FunctionPipeline.tsx` and `TracedCourseIntroduction.tsx` render every lesson of the three courses; the code trace (`CodeTrace.tsx`) moved from Module 5 to `implement/shared/`. `lib/course/traced-course-test-support.ts` (`describeTracedCourse`) gives each course the same structural tests: required parts, snippet drift, every quoted line real, finite trace data, links that resolve.
- **Shared synthetic model.** Modules 7 and 8 use one model: `content/transformer-architectures/model-data.ts` (12-token vocabulary, d_model 8, 2 heads, d_ff 16, two layers per stack, Pre-LN, LayerNorm, GELU, tied LM head). Every weight comes from a fixed seed and is labelled synthetic.

### Module 6: Transformer Blocks (complete, live)

A block wraps multi-head attention and a feed-forward network in residual connections and normalisation:

```
Pre-LN:  h = x + MHA(Norm₁(x)),  y = h + FFN(Norm₂(h))
Post-LN: h = Norm₁(x + MHA(x)),  y = Norm₂(h + FFN(h))
FFN(x) = act(x·W₁ + b₁)·W₂ + b₂      SwiGLU(x) = (SiLU(x·W_gate) ⊙ x·W_up)·W_down
```

**Library (`lib/transformer/`).** `activations.ts` (ReLU, exact GELU with a hand-written `erf`, tanh GELU, a stable sigmoid, SiLU), `layers.ts` (`feedForward`, `swiGlu` in the LLaMA convention without biases, `addResidual`, `layerNorm` with biased variance and ε = 10⁻⁵, `rmsNorm` with ε = 10⁻⁶, `dropout` that is the identity at inference), `block.ts` (`transformerBlock` in both arrangements, `transformerStack` with an optional final norm, at most 12 blocks), `cost.ts` (`blockParameterCount` reproduces GPT-2 small's 7,087,872 per block; `blockCost`, `stackEstimate`), `random.ts` (mulberry32). Attention is Module 5's `multiHeadAttention`, unchanged.

**Learn.** 14 sections in 4 chapters (layers and activations · feed-forward networks · residuals and normalisation · blocks, stacks and cost) with 22 figures computed from the worked example (two tokens, d_model 4, two heads).

**Experiment.** Six explorers: activations · FFN and SwiGLU · residual connections · LayerNorm and RMSNorm · Pre-LN versus Post-LN · stacks and costs.

**Implement.** An introduction and 12 lessons in 5 chapters: linear layers · activations · FFN · SwiGLU · residuals · LayerNorm · RMSNorm · Pre-LN · Post-LN · stacking · parameters, complexity and memory · edge cases and testing. Course logic in `lib/transformer-course/`.

### Module 7: Transformer Architectures (complete, live)

```
encoder-only (BERT)       ids → embed + positions → N bidirectional blocks → final norm → (MLM head)
decoder-only (GPT)        ids → embed + positions → N causal blocks → final norm → LM head (no cross-attention)
encoder-decoder (T5)      source → encoder → memory;  target → N decoder layers
                          (causal self-attention, cross-attention Q from decoder / K, V from memory, FFN) → LM head
```

**Library (`lib/architectures/`).** `encoderMask`, `decoderMask`, `crossMask` (built from Module 5's mask helpers), `crossAttention` (source and target lengths may differ; weights are [n_t × n_s]), `decoderLayer` (Pre-LN and Post-LN, three norms), `describeModel` (configuration check), `embedTokens` (sinusoidal positions added once), `vocabularyProjection` (tied h·Eᵀ or an untied head), `encoderForward`, `decoderOnlyForward`, `encoderDecoderForward`; `cost.ts` (`architectureParameterCount` reproduces GPT-2 small's 124,439,808 once learned positions are added). Tests check causal isolation, padding invariance and cross-attention shapes.

**Learn.** 12 sections in 4 chapters (the original architecture · attention patterns · three families · objectives and choices), covering masked language modelling, next-token prediction, conditional generation and teacher forcing (conceptually; nothing is trained).

**Experiment.** Six explorers: families and tensor flow · bidirectional versus causal masks (plus prefix LM and sliding window) · cross-attention · encoder-only, decoder-only and encoder-decoder forward passes, with sequences edited token by token.

**Implement.** An introduction and 10 lessons: configuration and types · encoder masks · causal masks · cross-attention · encoder stack · decoder-only stack · the encoder-decoder decoder layer · the complete encoder-decoder pass · vocabulary projection and task outputs · testing and complexity. Course logic in `lib/architectures-course/`.

### Module 8: LLM Inference (complete, live)

```
logits [V] → repetition penalty → suppress <pad>, <bos> ─┬─ greedy: argmax
                                                        └─ sample: ÷T → softmax → top-k → top-p → renormalise → inverse CDF (seeded u)
loop until <eos>, max new tokens or the context limit;  KV cache: prefill once, then one token per step
```

**Library (`lib/inference/`).** `sampling.ts` (`logitsToProbabilities`, `greedyToken` with an allowed mask, `applyTemperature` refusing T ≤ 0 and overflowing z/T, `suppressionMask` and `allowedProbabilities` (suppression as a softmax over the allowed logits), `topKFilter`, `topPFilter` keeping the crossing token and at least one token, `renormalise`, `sampleIndex`, `applyRepetitionPenalty` in the CTRL convention, `chooseNextToken` returning each filter stage's flags), `kv-cache.ts` (`createKvCache`, immutable `appendToCache`, `prefill`, `decodeStep`), `generate.ts` (the loop, cached or not, with stop reasons), `cost.ts` (`kvCacheBytes`, `stepMultiplications` with GQA and SwiGLU options, `generationMultiplications`, `latencyMetrics`, an illustrative timeline). It reuses Module 7's decoder-only model. Greedy is a separate strategy, never “temperature 0”. Cached and uncached logits agree within 10⁻¹⁰ for Pre-LN and Post-LN.

**Learn.** 15 sections in 4 chapters (from logits to a choice · sampling · generating text · fast inference), including TTFT, time per output token, throughput, and that the KV cache does not remove attention over the growing context.

**Experiment.** Seven explorers: logits, softmax and temperature · greedy versus sampling · top-k and top-p · repetition penalty · the generation loop · KV cache · cost, memory and latency (GPT-2 small, LLaMA 2 7B and 70B sizes).

**Implement.** An introduction and 12 lessons: softmax · greedy · temperature · top-k · top-p · seeded sampling · repetition penalty · the generation loop · the KV cache · cached decoding steps · compute and memory estimates · latency metrics. Course logic in `lib/inference-course/`.

### Prompt Engineering · Modules 01–02 (feature branch, not merged)
- **Prompt Fundamentals:** what a prompt is and how it reaches the model, its six components (role, task, context, constraints, examples, output format), zero-shot prompting, prompt versus context engineering, instructions versus programmatic guarantees, ablation and controlled experiments. Running example: the specified PostgreSQL prompt. Experiment: Prompt Builder with three presets, Include switches, live preview, code-point counts, validation, Copy, Reset and a complete-versus-modified comparison.
- **Messages and Roles:** single string versus messages; system, developer, user, assistant and tool roles; provider differences; conversation history; why an acknowledgement is not a policy; stateless versus server-managed state; instruction priority versus factual trust; history and the context window. Experiment: Message Builder with keyboard-accessible reordering, tool call IDs, history on/off, educational JSON and a with/without-history comparison.
- **No model calls.** Nothing is sent anywhere; no responses, token counts, costs or latencies are shown. Hand-written assistant turns are labelled.

### Prompt Engineering · Module 03: Prompting Techniques (Milestone 02, merged as PR #14)
- **Learn:** 31 sections in 6 chapters: zero-, one- and few-shot prompting; in-context learning versus fine-tuning; selecting, ordering and balancing examples; conflicting demonstrations; role prompting versus API message roles; contrastive examples; explicit decision rules; Markdown, XML-style and JSON delimiters; trusted versus untrusted content; chain-of-thought and verifiable working; single- and multi-call decomposition; self-consistency; the limits of explanations; generate-and-verify; critique and refinement; independent verification; prompt chaining; workflows versus agents; controlled comparison. Each technique is tied back to tokens, attention, the context window and prefill.
- **Experiment:** eight explorers. Shot comparison derives the technique from active examples; role prompting compares personas and shows persona versus message role; contrastive SCIM 2.0 mapping with contradiction checks; delimiter builder with correct XML escaping and a synthetic injection; decomposition with a conceptual multi-call plan; generate-and-verify with hand-written candidates, real validators and a bounded retry; reasoning (five prompt modes, a cents-exact sports-academy calculation, self-consistency voting with ties and malformed samples, arithmetic verification by a restricted parser); chaining (an SVG workflow graph, hypothetical sequential and parallel latency, deterministic versus model routing, bounded refinement). The last two load on demand.
- **Implement:** fourteen guided lessons; seven run the code on learner input (`LessonRunner`). The last lesson runs chain plans with `async`/`await` against an injected, scripted mock model.
- **No model calls.** All sample outputs are hand-written and labelled; validators are deterministic code.

### Product principles (followed throughout)
- **Honest data.** Illustrative numbers are labelled. The site never claims compatibility with production tokenizers.
- **True maths vs pictures.** Similarity is always computed from the original vectors, never from projected screen points. This is enforced by the type system.
- **No arbitrary code execution.** Learners change inputs and choose implementations, but never type code that runs: no `eval` or `new Function`.
- **Accessibility.** Keyboard controls (arrow keys, +/− and 0 for the camera), visible focus, ARIA labels and live regions, reduced motion. Checked at 1440, 834 and 390 px wide.

---

## 2. Technology

### Stack
- **Framework:** Next.js 16.4.6 (App Router, Turbopack) with `cacheComponents` and `partialPrefetching` on. React 19.3.
- **Language:** strict TypeScript, with `exactOptionalPropertyTypes` and `noUncheckedIndexedAccess`.
- **Styling:** Tailwind CSS 4, dark design tokens (`bg-canvas`, `bg-surface`, `text-fg`, `text-muted`, `border-line`, `accent`).
- **Tests:** Vitest 4 in a node environment. 2,063 tests in 111 files on `main` after PR #14; see `docs/model-integration-architecture.md` for the current branch.
- **Runtime dependencies:** only `next`, `react` and `react-dom`. No chart, 3D or maths libraries. No backend or database.
- **CI:** GitHub Actions (`quality.yml`) runs test, typecheck and lint on every push and pull request.
- **Deployment:** Vercel Git integration. Branches get preview deployments, and `main` deploys to production.

### Directory layout
```
app/(workspace)/
  page.tsx                       dashboard
  learn/page.tsx                 module list
  learn/[moduleId]/              generic routes (no module needs them since V1)
  learn/tokenization/            dedicated routes: layout, page, experiment/, implement/
  learn/embeddings/              dedicated routes
  learn/positional-encoding/     dedicated routes
  learn/self-attention/          dedicated routes
  learn/multi-head-attention/    dedicated routes
  learn/transformer-blocks/      dedicated routes
  learn/transformer-architectures/  dedicated routes
  learn/llm-inference/           dedicated routes
  learn/prompt-fundamentals/     dedicated routes (Phase 02)
  learn/messages-and-roles/      dedicated routes (Phase 02)
  learn/prompting-techniques/    dedicated routes (Phase 02, Milestone 02)
content/                         typed data: modules, lessons, Implement lesson content, presets
  modules.ts                     curriculum groups, module catalogue, availability flags (what is published)
  module-registry.ts             experiences, status, hrefs, prerequisites, curriculum groups and numbering
  prompt-engineering/            Phase 02 presets, example conversation, Learn figure data
  lessons/                       Learn lessons as typed blocks
  implement/<module>/            Implement lesson content + generated code snippets
lib/                             pure logic, no React
  tokenization/, tokenizer-course/
  embeddings/                    vector maths, similarity, lookup, table, training, positional, neighbours
  embeddings-course/             Implement lesson code, candidate implementations, tests, registry
  course/                        shared course types: tests, runners, exercises, grading
  positional/                    sinusoidal, learned, RoPE, position vectors, pipeline, method comparison
  positional-course/             Positional Encoding Implement candidates, tests, runners, registry
  attention/                     single-head attention: matrices, projections, scores, softmax, masks, attention, cost
  attention-course/              Self-Attention Implement candidates, tests, runners, registry
                                 (attention/ also holds multi-head attention and its cost and memory counts)
  multi-head-course/             Multi-Head Attention Implement candidates, tests, runners, registry
  transformer/, transformer-course/       Module 6 library and course
  architectures/, architectures-course/   Module 7 library and course
  inference/, inference-course/           Module 8 library and course
  prompting/                     prompt construction, messages, demonstrations, personas, contrastive examples,
                                 delimiters, decomposition, validators, list operations and all lab reducers
  prompting-course/              reference tests for the two Phase 02 Implement courses
  visualization/                 renderer-neutral 3D/4D engine
components/
  learn/                         lesson renderer (optional chapters), module shell, route helpers
  attention/                     attention figures: matrices, projections, softmax, masks, heatmap
  multi-head/                    Multi-Head Attention figures and their shared UI (player, MathText, tensors)
  llm/                           the Modules 6–8 figure kit (lazy-loaded)
  prompting/                     Phase 02 Learn figures (Server Components) and semantic palette
  dashboard/                     welcome, progress, module cards, curriculum overview
  experiments/<module>/          Experiment labs (client components)
  experiments/shared/            number field, matrix grid, vector canvas, URL-hash hook
  implement/shared/              course navigator, code block, quiz, progress, runner, tests, exercise, guided lesson
  implement/<module>/            Implement labs
  visualization/                 SVG renderer, orbit controls, camera controls
scripts/generate-code-snippets.mjs
scripts/check-figure-layout.mjs  overlap, containment, wrapping and SVG-text audit of figures or lab panels
```

### Key architecture decisions

1. **Content is data.**
   - Lessons are typed `LessonBlock` unions: paragraph, list, callout, definitions, tokens, table, flow, pipeline, formula, matrix, vectors, heatmap, series, check, related, and the attention figures (tensor, projection, matmul, softmax, contributions, mask, attention, tokenFocus). One generic renderer draws any lesson.
   - A lesson may group its sections into `chapters`; the table of contents and the Implement navigator then group by chapter. Lessons and courses without chapters render exactly as before.
   - Tests check lesson consistency. For example, token pieces must join back into their source text.

2. **Availability flags control what learners see.**
   - `content/modules.ts` holds `availability: { learn: "lesson" | "overview", experiment: boolean, implement: boolean }` for each module.
   - Unpublished labs still render under `next dev` as a "Development preview".

3. **Each module with a lab gets its own route folder** (`components/learn/module-route/dedicated-routes.ts`).
   - Why: a route's client bundle includes every client component the route can render. Giving each module its own folder means each page ships only its own lab code, saving 27–77 KB per page.
   - These pages never read `params`, so they are fully static and navigate instantly.
   - The generic `[moduleId]` routes keep only the coming-soon modules, with `instant = false`.
   - A test keeps the list, the folders and the availability flags in sync.

4. **Server and client split.**
   - Lessons and Implement shells are Server Components. Only the interactive parts are client components.
   - The Experiment lab has a single client entry per module. Heavy explorers load lazily with `next/dynamic`.
   - Tab and lesson state live in the URL hash, read with `useSyncExternalStore`.

5. **Pure reducers for UI state.** All interaction state (lab state, similarity, vector space, tesseract, course progress) lives in pure reducers with unit tests.

6. **Safe "Implement" execution.**
   - The code shown is the code that runs. `npm run snippets` copies `#region` blocks and named functions from `lib/` into `code-snippets.generated.ts`.
   - Drift tests fail if a generated copy is stale.
   - Exercises choose between compiled candidate functions, and runners call compiled functions on the learner's input. Nothing is evaluated from text.

7. **Visualization engine** (`lib/visualization`, custom SVG with no Three.js; this was a deliberate decision).
   - Pipeline: world vector → (4D rotation, then perspective or orthographic projection to 3D) → camera or axis-plane view → `ScreenPoint {x, y, depth}`.
   - Rotation convention: plane (i, j) by α gives `xᵢ' = xᵢcosα − xⱼsinα` and `xⱼ' = xᵢsinα + xⱼcosα`.
   - 4D perspective: `(x,y,z)·D/(D−w)`, guarded against division by values near zero.
   - `buildScene` produces a renderer-neutral list of segments, arrowheads, polylines, points and labels. It is sorted by layer, then by depth (painter's algorithm).
   - Long segments are split into pieces of at most 1 depth unit, so crossing lines overlap correctly.
   - It never throws. Problems are reported in `issues`.
   - Projected points are objects, not arrays, so the type system blocks passing them to the similarity maths.
   - `SceneSvg` maps tones to Tailwind classes. It fades far geometry and supports drag, wheel and keyboard orbit.

8. **Curriculum groups in the registry.**
   - `CURRICULUM_GROUPS` holds each phase's title, summary and upcoming topics; every module has a `group`, and `groupOrder` (its number within the group) is derived.
   - Upcoming topics are strings, not `ModuleId`s, so they can never be routed or linked; unknown routes keep returning 404.
   - `order` (whole path) still drives prerequisites and previous/next, so the pager continues from LLM Inference into Prompt Fundamentals.

9. **Guided Implement lessons for application code.** Phase 02 courses use `GuidedLessonContent` and `GuidedLesson`: real code, line-by-line walkthrough, data flow, computed worked example, concepts, complexity, alternatives, runnable tests, exercises, mistakes and a quiz. `lib/prompting-course/courses.test.ts` checks snippet freshness, verbatim walkthrough lines, every reference test, links and quiz shape.

10. **Static Learn figures stay on the server.** The Phase 02 figures (`components/prompting/PromptingFigure.tsx`) are Server Components; only the interactive labs (the two builders and the Prompting Techniques lab) are Client Components.

11. **Prompting Techniques derive, never store.** The shot technique is computed from the active demonstrations; mode buttons only switch examples on or off. Generic immutable list operations (`lib/prompting/list-ops.ts`) serve demonstrations, contrastive examples and task steps, and one focus hook (`useFocusAfterChange`) handles keyboard reordering in all three editors.

### Engineering rules followed
- No new dependencies without approval.
- No `Set`, `Map`, `WeakSet` or `WeakMap`.
- No `eval` or `new Function`.
- Read `AGENTS.md` and the Next.js docs bundled in `node_modules/next/dist/docs/` before changing Next code. This Next version differs from older training data.
- Never commit `.env` files or print secrets.
- Separate commits per milestone. Conventional commit messages.
- Verify every change with tests, typecheck, lint, a production build, and browser checks at three widths.

### Quality status
- **Checks:** all 26 routes (dashboard, `/learn`, 24 module experiences) return 200; unknown modules return a real 404.
- **V1 release (PR #9, `6a8a2af`), verified before merging:**
  - 1,788 tests in 91 files pass; typecheck, lint and `git diff --check` exit 0; a clean production build succeeds (35 static pages).
  - `scripts/check-figure-layout.mjs` finds 0 problems on all 59 Module 06–08 pages (3 Learn lessons, 19 explorers, 3 introductions and 34 lessons) at 1440, 834 and 390 px.
  - The Module 06–08 pages, the dashboard and `/learn` have no page overflow, console errors, alerts or preview banners at the three widths; transitions switch off under reduced motion.
  - Regression: the 17 pages of Modules 01–05, the dashboard and `/learn` render exactly the same text as `main` (`d5a77d4`), with no console errors. Their JavaScript is unchanged (within 1 KB) or smaller.
  - Bundles: Module 06–08 pages load 707–788 KB of decoded JavaScript (Multi-Head Attention: 824 KB). The figure kit loads lazily, so other pages carry none of it.
  - Cached and uncached decoding agree within 10⁻¹⁰; GPT-2 small's 7,087,872 parameters per block and 124,439,808 in total are reproduced.
  - With every module on its own route folder, the generic `[moduleId]` route prerenders a reserved placeholder (`genericRouteModuleIds`) because Cache Components requires at least one parameter; it renders the 404 page.

- **Stabilization (PR #10, live):** see `docs/v1-stabilization-report.md` for the defects fixed in `lib/inference/sampling.ts` and the regression tests.
  - 1,797 tests in 91 files pass; `npm run typecheck`, `npm run lint`, `npm run build` (35 static pages) and `git diff --check` exit 0.
  - All 26 routes return 200 and render without overflow, console errors or preview banners at 1440, 834 and 390 px; all 26 internal link targets return 200.
  - The LLM Inference Learn page, 7 explorers and 13 Implement pages have 0 layout problems at the three widths.

- **Phase 02, Milestone 02: Prompting Techniques (merged as PR #14 and deployed; closed with four more Implement lessons):** see `docs/phase-02-milestone-02-report.md`.
- **Phase 02, Model Integration Foundation:**
  - M1 (contract, capability registry, validation, policy and limiters in `lib/llm/`) merged as PR #15.
  - M2, the Prompt Studio frontend at `/playground/prompt-studio`, merged as PR #16 and live.
  - M3, the secure execution backend (`lib/server/`, `app/api/llm/*`), merged as PR #17 and live, with no provider wired in, so execution is unavailable.
  - M4A, the Anthropic adapter on `@anthropic-ai/sdk` with the M3 review corrections and the Studio's execution states, merged as PR #19 and live; execution stays disabled in every deployment until M4B is approved.
  - M4B pre-activation corrections, merged as PR #21 (`f9707dc`) and live: outbound requests refuse redirects, and the Studio follows the limits the server publishes (`LLM_ALLOWED_EFFORT` added). 2,297 tests in 129 files. M4B then activated real execution once on 2026-12-28. The first controlled run on Claude Haiku 5.5 returned `SELECT id, name FROM employees WHERE department = 'Engineering';` with 85 input and 27 output tokens (provider-reported), 605 ms on the server and 988 ms in the browser. The owner reports two intentional requests in total. Production then returned to disabled. See `docs/phase-02-m4b-activation-report.md`.
  - M5, streaming over Server-Sent Events (protocol, pure SSE parser, `executeStream`, Anthropic `stream()`, Studio streaming states), merged in PR #24 (`ce4cfbe`) and live with execution and streaming off (verified 2026-12-30: API refuses with 503, Studio and 108 route loads clean); no live streaming call made. 2,374 tests in 134 files; 53/53 browser checks. See `docs/phase-02-m5-streaming-report.md`.
  - See `docs/model-integration-architecture.md` (§11–§13), `docs/phase-02-m3-secure-backend-report.md` and `docs/phase-02-m4-anthropic-integration-report.md`.
  - 1,972 tests in 104 files; typecheck, lint, `git diff --check`, snippets and build exit 0 (44 static pages; the three new routes static).
  - 35 routes × 3 widths without overflow or console errors; all internal links 200; unknown and upcoming URLs 404; layout checker clean on the new pages and every explorer tab.
  - JavaScript: every existing route identical to `main` (route JS with prefetch blocked, totals and gzip); new routes 475.0 / 531.0 / 515.7 KB route JS (Learn / Experiment / Implement).

- **Phase 02, Milestone 01 (feature branch, not merged):** see `docs/phase-02-milestone-01-report.md`.
  - After the stabilization pass: 1,914 tests in 101 files; typecheck, lint, `git diff --check` and snippets exit 0; build exit 0 (41 static pages, all six new routes static).
  - 32 routes × 3 widths without overflow or console errors; 32 internal links 200; unknown and upcoming topic URLs 404; layout checker clean on all 30 module pages except the pre-existing `series` chart text on Positional Encoding at 390 px.
  - JavaScript: every existing page's own JavaScript is unchanged (within 0.2 KB). Pages of Modules 04–08 (except the Multi-Head Attention Learn page) download 29–63 KB decoded / 8.7–20.4 KB gzip more in background prefetches of their Experiment and Implement tabs, because Turbopack re-groups the shared lesson-shell and Implement modules once the new Implement pages share them. With RSC prefetch blocked the sizes are identical. Documented and accepted: no supported Turbopack setting controls this, and the code workarounds cost more (see the milestone report).

- **Final polish (PR #10, live):** see `docs/visual-gap-audit.md`.
  - One more defect fixed: `decodeStep` accepted a KV cache whose layers held different numbers of positions and decoded at a wrong position; it now refuses it (`shape-mismatch`), with a regression test.
  - Tokenization Learn: six computed figures (granularity, vocabulary size, padding and mask, BPE training stepper replacing the static merge table, UTF-8 bytes, WordPiece longest match) from the new tested `bpeTrainingSteps`, plus 7 knowledge-check questions. Embeddings Learn: 7 questions.
  - `/learn` curriculum map (Server Component, no client JavaScript); semantic colours shared via `components/llm/tones.ts`.
  - Decoded JavaScript: `/learn/tokenization` 619 → 646 KB (one lazy figure chunk); `/learn`, `/learn/embeddings` unchanged; `/learn/llm-inference` 790 → 792 KB.
  - Raster module artwork is not generated; requests are in `docs/image-asset-requests.md`.

---

## 3. History (merged pull requests)
| PR | Contents |
|---|---|
| #1 | Foundation: app shell, dashboard, module catalogue, Learn module, Tokenization Visual Lab |
| #2 | Tokenization Implementation Lab (12 lessons), curriculum consistency |
| #3 | Embeddings Learn lesson, Experiment (lookup, matrix size, 2D similarity), Implement lesson 1 |
| #4 | Visualization engine, 3D/4D/tesseract explorers, Implement lessons 2–7, Learn → lab links |
| #5 | Per-module route bundles, removal of the Suspense dev warning, depth-sorting fix for 3D lines |
| #6 | Positional Encoding Learn (14 sections), Experiment (6 explorers), Implement (10 lessons) |
| #7 | Self-Attention Learn (15 sections), Experiment (6 explorers), Implement (15 lessons) |
| #8 | Multi-Head Attention Learn (14 sections), Experiment (6 explorers), Implement (12 lessons) |
| #9 | V1 completion: Transformer Blocks, Transformer Architectures and LLM Inference (Learn, Experiment, Implement) |

---

## 4. Known limitations and open decisions
- **Learners can't write their own code.** Implement exercises are "assemble" or "choose", not free coding. Real code entry would need a sandbox, for example a Web Worker with a restricted interpreter, which would likely mean a new dependency. This needs a product decision.
- **Progress is per visit.** No persistence: that would need localStorage or a backend.
- **Depth sorting is per piece, not per pixel.** That's fine for line art, but solid surfaces aren't supported.
- **The layout audit is a script, not part of `npm test`.** `scripts/check-figure-layout.mjs` needs a running build and Chrome; it is run by hand during QA.
- **Examples are illustrative.** Embeddings, queries, keys, values and every weight matrix are hand-made; learned tables are seeded or hand-made; nothing is trained.
- **Attention is unbatched and unfused.** Batching appears only in Module 5's counts; dropout, fused kernels, MQA/GQA implementations and reduced precision are out of scope.
- **Synthetic models generate meaningless text.** Modules 7–8 run a seeded, untrained model; greedy decoding on it loops quickly. Decoding mechanics are exact, outputs are not language, and the model's behaviour is not evidence about trained models.
- **Special-token suppression is a choice of this course.** Generation suppresses `<pad>` and `<bos>`; which tokens to suppress depends on the model and the task.
- **Phase 02 runs no model.** Prompt ablation stops at constructing and comparing prompts; measuring outcomes needs model calls (a later, separately approved milestone). Character counts are code points, not tokens. The message JSON is educational, not any provider's request format.
- **Prefetch overlap (Phase 02 branch).** Learn and lab pages of Modules 04–08 prefetch 8.7–20.4 KB (gzip) more JavaScript for their sibling tabs, because Turbopack re-groups shared chunks; each page's own JavaScript is unchanged.
- **Cost and latency are estimates.** Multiplication counts cover large matrix products only; timelines come from an illustrative model, not measurements. Beam search, batching, paged caches and speculative decoding are explained or omitted, not implemented.

## 5. V1.1 backlog (recorded, not implemented)
V1 is complete. These enhancements are deliberately left for a later V1.1; none blocks maintenance.

| Area | Item |
|---|---|
| Illustrations | Remaining figures for Modules 02–04 and a Unigram figure for 01 (`docs/visual-gap-audit.md`); the shared `series` chart's SVG text is small at 390 px. |
| Module artwork | Generate and integrate the eight module illustrations requested in `docs/image-asset-requests.md`. |
| Visual consistency | Bring earlier modules to the visual depth of Modules 05–08 (one figure kit, consistent colour roles). |
| Progress | Persist learning progress locally (currently per visit only). |
| Advanced inference | Beam search, batched and paged KV caches, speculative decoding, quantised caches, measured (not illustrative) latency. |
| Coding | A sandboxed environment where learners write and run their own code (needs a product decision and likely a dependency). |
| Accessibility | A manual screen-reader and keyboard audit of every explorer; automated focus-visible checks; contrast review of figure colours. |
| Routing | The generic `[moduleId]` route now serves no module; decide whether to keep it for future modules. |
| Header brand (mobile) | Since PR #22 (`components/layout/Brand.tsx`: `tracking-wide` at every width, one `gap-3`), the header name truncates to "NEURAL PLAYGROU…" at 390 px. Seen in the M5 browser QA screenshots; left as is, separate from M5. Fix options: keep `tracking-wide` from `sm:` up, or allow a smaller size or no tracking below `sm`. |

| Bundles | Re-measure the tab-prefetch overlap after Next.js upgrades (method in `docs/phase-02-milestone-01-report.md`); adopt a supported client-chunking option if one appears. |

The later phases (Prompt Engineering beyond Milestone 01, RAG and Retrieval, Agentic AI and MCP, Practical AI Projects) are now part of this application, as curriculum groups in the same registry; each milestone is approved separately.

### How to add a module (checklist)
1. Content: `content/lessons/<id>.ts`, registered in `content/lessons/index.ts`.
2. Pure logic in `lib/<id>/` with tests.
3. Labs in `components/experiments/<id>/` and `components/implement/<id>/`. Implement code goes through `#region` snippets and `npm run snippets`.
4. A route folder `app/(workspace)/learn/<id>/`: `layout.tsx`, `page.tsx`, `experiment/page.tsx` and `implement/page.tsx`. Copy the Embeddings folder and add the ID to `DEDICATED_ROUTE_MODULES`.
5. Set the module's `group` and flip `availability` in `content/modules.ts`; remove the topic from that group's `upcoming` list.
6. Run `npm test`, `npm run typecheck`, `npm run lint` and `npm run build`, then check in a browser.
