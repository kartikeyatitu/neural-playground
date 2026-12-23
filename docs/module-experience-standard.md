# Module experience standard

Every Neural Playground module offers three experiences. This document defines what a
**complete** module contains, records where each piece of module information lives, and
tracks current coverage. It is the target for future modules, not a description of what
already exists everywhere.

## Where module information lives (single source of truth)

| Information | Source | Used by |
| --- | --- | --- |
| Module ID and path order | `MODULE_IDS` in `content/modules.ts` | URLs, prerequisites, pager |
| Curriculum group, number within the group | `group` in `MODULE_DETAILS`; `CURRICULUM_GROUPS` (title, summary, upcoming topics); `getCurriculumGroups()` and `moduleNumberLabel()` in `content/module-registry.ts` | Sidebar groups, `/learn` sections, dashboard overview, module header ("Prompt Engineering · Module 01 of 12") |
| Title, short description (`summary`), introduction, objectives | `MODULE_DETAILS` in `content/modules.ts` | Sidebar, dashboard cards, `/learn` hub, module header, page metadata, Learn page |
| Prerequisites | `prerequisites` in `content/modules.ts` | "Before you start" line on every Learn page |
| Experience availability | `availability` in `content/modules.ts`, read through `getExperienceStatus()` | Experience tabs and badges, next-step links, Experiment and Implement routes |
| What each experience is for | `MODULE_EXPERIENCES` in `content/module-registry.ts` | Next-step links, coming-soon messages, page metadata |
| Full Learn lesson | `content/lessons/<module>.ts`, registered in `content/lessons/index.ts` | Learn page |

Rules:

- Never repeat a module's title or description elsewhere; read it from `learningModules`.
- When a module gains an experience, change its `availability` and register the component
  in that experience's page in the module's own route folder (`app/(workspace)/learn/<id>/`;
  every V1 module has one). The generic `[moduleId]` routes then serve no module and prerender a
  reserved placeholder (`genericRouteModuleIds()`), because Cache Components needs at least one
  parameter.
  A test fails if `availability.learn` disagrees with the lesson registry.
- Use coming-soon messages only for experiences whose `availability` is not set.
- A planned topic that is not built is a string in its group's `upcoming` list, never a `ModuleId`:
  it has no route and is never a link. Building it means adding a `ModuleId` and removing the string.

## Status labels

| Status | Meaning | Tab badge |
| --- | --- | --- |
| `available` | Built and working | none |
| `overview` | Learn only: introduction, prerequisites and objectives, without the full lesson | "Overview" |
| `upcoming` | Not built; the route says so honestly | "Soon" |

## Learn: understand the concepts

- [ ] Introduction
- [ ] Learning objectives
- [ ] Prerequisites
- [ ] Detailed conceptual explanations, in numbered sections
- [ ] Diagrams and visual explanations
- [ ] Mathematical explanations where relevant, with every variable defined
- [ ] Practical examples, with illustrative data clearly labelled
- [ ] Summary
- [ ] Knowledge checks

Lessons are typed data (`content/lessons/types.ts`) rendered by the shared `LessonView`. Available
blocks: paragraph, list, callout, definitions, tokens, table, flow, pipeline, `formula` (every
symbol defined), `matrix` (with optional highlighted lookup), `vectors` (2D diagram with arrows
and angles), `heatmap` (diverging colour grid with its values in a table), `series` (line chart
with its values in a table), `check` (multiple-choice knowledge check), the attention figures
(`tensor`, `projection`, `matmul`, `softmax`, `contributions`, `mask`, `attention`, `tokenFocus`)
`multiHead` (one of the Multi-Head Attention figures, typed in
`content/multi-head-attention/figure-types.ts`) and `llm` (one of the eight figure kinds shared by
Modules 06–08 — stages, vectors, curves, diagram, masks, distribution, generation, bars — typed in
`content/llm/figure-types.ts` and lazy-loaded). Sections may state an `objective`. Compute worked numbers from example data
rather than typing them, and label all illustrative values.

## Visual-first learning standard (from Module 05)

Every Learn lesson teaches through pictures first and prose second. A complete lesson meets all
of these:

- [ ] **Coverage.** Every section has at least one visualization, and the lesson has roughly 1.5
      meaningful visualizations per section (Module 05: 24 across 14 sections). Formulas and plain
      tables do not count; they accompany visualizations.
- [ ] **Every visualization teaches one idea.** No decorative images, and no two figures showing
      the same thing the same way. If a figure can be deleted without losing an idea, delete it.
- [ ] **Readable notation.** Subscripts and superscripts are rendered (Qᵢ, dₖ, Wᴼ), not written as
      `Q_i`; figure data uses `_x` / `^x`, which `MathText` renders, and code names stay in backticks.
- [ ] **Computed, never typed.** Figure data comes from the module's tested library when the
      lesson loads (Module 05: `content/multi-head-attention/lesson-figures.ts`). Components only
      draw; any extra calculation lives in a tested pure helper, not in the component.
- [ ] **Interaction where it adds understanding.** Token, head or variant selection, matrix
      inspection (choose a cell, see its working), and play / pause / step / reset for processes
      that unfold in steps (splitting, concatenation, rotation, pipelines). Static diagrams are
      fine for architecture.
- [ ] **One visual language.** The same colour always means the same thing within a module and
      across modules: Q sky, K emerald, V violet (`ROLE_STYLE`); head 1 amber, head 2 pink
      (`components/multi-head/palette.ts`); each tensor dimension has its own colour with a legend.
      Colour is never the only cue: every coloured thing is also named in text.
- [ ] **Accessible.** Real table headers for matrices, `aria-label`s on SVGs describing what they
      show, `aria-pressed` toggle buttons, polite live regions announcing animation steps, visible
      focus outlines, full keyboard operation.
- [ ] **Reduced motion.** Transitions use Tailwind's `motion-safe:` variants, so they switch off
      under `prefers-reduced-motion`; nothing plays automatically; playback still steps, more slowly.
- [ ] **Responsive.** No page-level horizontal overflow at 390, 834 or 1440 px. Wide matrices scroll
      inside a focusable region; diagrams reflow or use a viewBox that keeps text legible at 390 px.
- [ ] **No overlap inside figures.** Page-level overflow checks miss matrices that overlap each other
      inside a figure. Run `node scripts/check-figure-layout.mjs <page url> <chrome debugging port>`
      against a production build: at 1440, 834 and 390 px it fails on overlapping matrices or diagrams,
      elements escaping their figure (outside a scrolling region), tensor shapes wrapping inside their
      brackets, and SVG text rendering below 9 px or above 20 px. Matrix components must never shrink
      below their table width in a flex row (`shrink-0`, not `min-w-0`). The same script audits
      Experiment panels with a third argument, e.g. `"main section[aria-labelledby]"`, and Implement
      lessons with `"main figure"`. SVGs whose viewBox is small must cap their rendered width (for
      example `max-width: 1.3 × viewBox width`) and keep a minimum width inside a scroll region, so
      their text stays between 9 and 20 px at every screen width.
- [ ] **Light on other pages.** Interactive figures are loaded lazily (`React.lazy`) from a small
      Client Component, so only the module that uses them downloads their code.
- [ ] **Honest.** Illustrative weights are labelled as hand-chosen; learned behaviour (for example
      what an attention head "does") is never presented as designed or guaranteed.

A visual audit of all eight modules against this standard, with what was retained, improved and
added, is in [`docs/visual-gap-audit.md`](visual-gap-audit.md).

### Platform visual conventions

**Figure kits.** Every lesson figure family follows one pattern: data computed in
`content/<module>/lesson-figures.ts` from the module's library, a typed figure union in
`content/<module>/figure-types.ts`, and a Client Component switch loaded through a tiny
`React.lazy` view, so only the page that uses it downloads it. Families: attention
(`components/attention`), Multi-Head (`components/multi-head`, which also exports the shared kit:
`MhFigure`, `usePlayer`, `PlayerControls`, `ToggleGroup`, `Scroll`, `MathText`), Modules 06–08
(`components/llm`) and Tokenization (`components/tokenization`). Reuse the kit; do not start a new
framework.

**Semantic colours** (`components/llm/tones.ts`, usable from Server Components):

| Role | Colour | Used for |
| --- | --- | --- |
| `input` | slate | text, token IDs, embeddings, positions |
| `attention` | sky | attention sub-layers, scores, weights |
| `ffn` | violet | feed-forward networks |
| `norm` | teal | LayerNorm / RMSNorm |
| `residual` | amber | residual additions |
| `logits` | rose | logits, vocabulary projection |
| `output` | emerald | probabilities, the chosen token |
| `cache` | orange | KV cache, the generation loop |
| `muted` | slate-500 | masked or inactive items |

Q, K and V keep their roles from Module 04–05 (`ROLE_STYLE`: Q sky, K emerald, V violet), heads keep
`components/multi-head/palette.ts`, and token chips cycle through
`components/experiments/tokenization/token-colors.ts` in Learn and Experiment alike. Colour is never
the only cue: special tokens are dotted and labelled, unknown tokens dashed, padding hatched, masked
cells shown as −∞, chosen items marked in text (“← merge”, “✓ found”, “new”).

**Notation.** Shapes in brackets with ×, e.g. `[t × d]`; subscripts via `MathText`; code names in
backticks; numbers that the reader must compare are written, not only drawn as bars.

**Animation.** Only for sequence, transformation or flow. Learner-controlled (Play / Back / Step /
Reset, current step announced in a polite live region); nothing autoplays; transitions use
`motion-safe:` so reduced motion switches them off while stepping still works.

**Synthetic data honesty.** Toy vocabularies, seeded weights and illustrative timings are labelled
where they appear. Never present a toy token ID as a GPT, Claude or Llama ID.

**Performance.** Server Components for static diagrams (the `/learn` curriculum map ships no
JavaScript); lazy chunks for interactive figure families; no charting, animation or image
libraries. Raster artwork, if added, follows `docs/image-asset-requests.md`.

### Prompt Engineering conventions (Phase 02)

- **No model calls, no invented outputs.** Labs construct prompts and requests deterministically and say
  so on the page. Never show a model response, token count, cost or latency that was not measured.
  Example assistant turns are written by hand and labelled.
- **Counts say what they count.** Characters are Unicode code points (`textStats`), labelled "not tokens".
- **Provider formats are examples.** Educational JSON is provider-neutral and says it is not a complete
  request for any provider (a text-only subset may coincide with one provider's `messages` shape);
  provider-specific claims tell the learner to check current documentation.
- **Semantic colours** (`components/prompting/palette.ts`), always paired with a text label:

  | Prompt component | Colour | Message role | Colour |
  | --- | --- | --- | --- |
  | Role | violet | System | teal |
  | Task | sky | Developer | indigo |
  | Context | slate | User | sky |
  | Constraints | rose | Assistant | emerald |
  | Examples | amber | Tool result | orange |
  | Output format | emerald | | |

- **Static figures are Server Components** (`PromptingFigure`); only builders are Client Components.
- **Implement courses** use `GuidedLessonContent` / `GuidedLesson` (application code has no tensors to
  trace): real code, walkthrough, data flow, computed worked example, concepts, complexity, alternatives,
  runnable tests, exercises with solutions, mistakes and a quiz.
- **Reordering** uses labelled Up/Down buttons, restores focus after each move and announces the result
  in a polite live region; no drag and drop. Shared list operations live in `lib/prompting/list-ops.ts` and
  the focus hook in `components/experiments/prompting-techniques/ui.tsx`.
- **Sample outputs are labelled.** Any output shown as if from a model (examples, generate-and-verify
  candidates) is written by hand and says so; validators that check them are real code.
- **The technique is derived, never stored.** Labels such as zero-, one- or few-shot are computed from the
  data actually placed in the prompt.
- **Delimiters are not described as security.** Escaping keeps structure intact; the page always says the
  model can still follow injected text.

## Experiment: explore interactively

- [ ] Interactive controls with keyboard access
- [ ] Visual demonstrations
- [ ] Adjustable parameters
- [ ] Step-by-step execution (next, previous, play, reset)
- [ ] Intermediate outputs at every stage
- [ ] Explanations of results
- [ ] Educational limitations clearly identified (simplified data, hand-assigned values)
- [ ] Deterministic presets and a reset; synthetic values come from a fixed seed and are labelled
      “synthetic”, never presented as learned
- [ ] Every number from the module's tested library, through a pure, unit-tested `view` function per
      explorer; components only render (no arithmetic in JSX)
- [ ] Notation rendered the same way as Learn (subscripts, superscripts), also in presets and options
- [ ] Changing a setting never discards the learner's other settings or the stage they are inspecting

## Implement: build it yourself

- [ ] Concept explanation and problem statement
- [ ] Algorithm walkthrough
- [ ] Pseudocode
- [ ] TypeScript implementation, shown from the real source (`npm run snippets`)
- [ ] Code explanations of the important functions
- [ ] Execution output on the learner's own input
- [ ] Unit tests, run in the browser and by Vitest
- [ ] Exercises with tested solutions
- [ ] Time and space complexity, stating time, auxiliary space and total space, and whether inputs
      and the returned result are counted
- [ ] (From Module 05) A connection to the Learn section and Experiment explorer that practise the lesson
- [ ] (From Module 05) An implementation diagram that shows where the lesson's function sits
- [ ] (From Module 05) A code trace: the real source with the running line highlighted, stepped through
      beside the matrices, slices, loop iterations and values that line touches (computed by the
      library, never typed by hand); every quoted line is checked to appear verbatim in its snippet
- [ ] (From Module 05) A line-by-line walkthrough, the JavaScript/TypeScript concepts used and why,
      and mistakes with their consequences

Implementations run as compiled code. Never evaluate learner-supplied code with `eval` or
`Function`; adding real code editing needs a sandbox and a separate decision.

## Current coverage

| Module | Learn | Experiment | Implement |
| --- | --- | --- | --- |
| 01 Tokenization | Lesson | Available | Available (12 lessons) |
| 02 Embeddings | Lesson (12 sections) | Available (6 explorers: lookup, matrix size, 2D similarity, 3D vectors, 4D vectors, tesseract) | Available (introduction and 7 lessons) |
| 03 Positional Encoding | Lesson (14 sections, with knowledge checks) | Available (6 explorers: order, sinusoidal matrix, frequencies, learned table, RoPE, compare) | Available (introduction and 10 lessons) |
| 04 Self-Attention | Lesson (15 sections in 5 chapters, with knowledge checks) | Available (6 explorers: projections, scores, scaling and softmax, heatmap and output, masks, pipeline) | Available (introduction and 15 lessons in 5 chapters) |
| 05 Multi-Head Attention | Lesson (14 sections in 4 chapters, 25 visualizations, knowledge check in every section) | Available (6 explorers: configuration and shapes, projections and splitting, one head, comparing heads, concatenation and Wᴼ, complete layer) | Available (introduction and 12 lessons in 5 chapters, with code traces) |
| 06 Transformer Blocks | Lesson (14 sections in 4 chapters, 22 visualizations, knowledge checks) | Available (6 explorers: activations, FFN and SwiGLU, residuals, LayerNorm and RMSNorm, Pre-LN versus Post-LN, stacks and costs) | Available (introduction and 12 lessons in 5 chapters, with code traces) |
| 07 Transformer Architectures | Lesson (12 sections in 4 chapters, 15 visualizations, knowledge checks) | Available (6 explorers: families, masks, cross-attention, encoder-only, decoder-only, encoder–decoder) | Available (introduction and 10 lessons in 4 chapters, with code traces) |
| 08 LLM Inference | Lesson (15 sections in 4 chapters, 22 visualizations, knowledge checks) | Available (7 explorers: softmax and temperature, greedy versus sampling, top-k and top-p, repetition penalty, generation loop, KV cache, cost, memory and latency) | Available (introduction and 12 lessons in 4 chapters, with code traces) |

| P2·01 Prompt Fundamentals | Lesson (15 sections in 3 chapters, 3 figures, 7 questions) | Available on the feature branch (Prompt Builder, ablation comparison) | Available on the feature branch (introduction and 6 guided lessons) |
| P2·02 Messages and Roles | Lesson (12 sections in 3 chapters, 5 figures, 7 questions) | Available on the feature branch (Message Builder, history comparison) | Available on the feature branch (introduction and 6 guided lessons) |
| P2·03 Prompting Techniques | Lesson (20 sections in 4 chapters, 6 figures, 9 questions) | On `feature/prompting-techniques` (6 explorers: shots, roles, contrastive, delimiters, decomposition, generate and verify) | On `feature/prompting-techniques` (introduction and 10 guided lessons, 4 with learner-input runners) |

All 24 Phase 01 experiences are live (V1, PR #9); the 6 Phase 02 experiences are not merged yet. Modules 06–08's Implement
courses share one layout (`TracedLessonContent`, `TracedLesson`) and one structural test suite
(`describeTracedCourse`). Modules 07–08 run one seeded, untrained model, labelled synthetic
everywhere it appears.

### Gaps against this standard

- **Phase 02 modules** stop at constructing prompts and requests: no model is called, so ablation outcomes
  are not measured; Implement lessons have exercises with written
  solutions, not runnable learner code.

- **Tokenization Learn** gained six computed figures and seven knowledge-check questions in
  PR #10. It still has no Unigram figure (the Experiment has one).
- **Embeddings Learn** gained seven knowledge checks in PR #10;
  its training and static-versus-contextual figures are still proposals.
- **Embeddings Experiment** has no explorer for training or positional embeddings; both are taught in its Implement lessons.
- **Tokenization Implement** shows tested exercise solutions; learners cannot edit and run their own code.
- **Positional Encoding Implement** has no separate pseudocode or time-and-space-complexity sections; learners choose between tested implementations rather than editing code.
- **Self-Attention Implement**, like Positional Encoding, has learners choose between tested implementations rather than edit code; cost is covered in the last lesson, not per lesson.
- **Multi-Head Attention and Modules 06–08**, like the earlier courses, let learners choose between
  tested implementations rather than edit code.
- **Modules 02–04 Learn** still fall short of the visual-first standard in places; see `docs/visual-gap-audit.md`.
- **Modules 07–08** run a synthetic, untrained model: generated words are meaningless, and greedy
  decoding loops quickly. Cost and latency figures are estimates (large matrix products only;
  an illustrative timing model).
- **The shared `series` chart** renders SVG text below the 9 px audit floor at 390 px (pre-existing,
  Modules 01–05); Modules 06–08 use the `curves` figure instead.
