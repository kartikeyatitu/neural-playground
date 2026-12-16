# Neural Playground: product and technical report

As of 16 December 2026. Live at https://neural-playground-self.vercel.app; the live site reflects `main`.
Repository: `kartikeyatitu/neural-playground` (private). Five pull requests merged into `main`.
Module 3 (Positional Encoding) is complete on branch `feature/positional-encoding`. It is not yet committed, merged or deployed.

This report gives an AI assistant or a new collaborator enough context to plan and build the next modules.

---

## 1. Product

### What it is
An interactive learning platform that teaches how large language models and Transformers work. It starts from raw text and builds up to the model. Learners read, manipulate and implement each idea. No account, no backend: everything runs in the browser.

### Structure: 8 modules × 3 experiences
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
| 3 | Positional Encoding | Full lesson (14 sections) | ✅ On branch (6 explorers) | ✅ On branch (10 lessons + intro) |
| 4 | Self-Attention | Overview only | Coming soon | Coming soon |
| 5 | Multi-Head Attention | Overview only | Coming soon | Coming soon |
| 6 | Transformer Blocks | Overview only | Coming soon | Coming soon |
| 7 | Transformer Architectures | Overview only | Coming soon | Coming soon |
| 8 | LLM Inference | Overview only | Coming soon | Coming soon |

The rest of the site:
- The dashboard features four modules.
- `/learn` lists every module.
- Each module page shows its prerequisites and previous/next navigation, plus "next steps" links between experiences.
- `docs/module-experience-standard.md` defines what every module must provide.

### Module 1: Tokenization (complete)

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

### Module 2: Embeddings (complete)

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

### Module 3: Positional Encoding (complete on branch `feature/positional-encoding`, not yet merged)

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
- **Tests:** Vitest 4 in a node environment. 557 tests in 38 files on `main`; 801 tests in 52 files on `feature/positional-encoding`.
- **Runtime dependencies:** only `next`, `react` and `react-dom`. No chart, 3D or maths libraries. No backend or database.
- **CI:** GitHub Actions (`quality.yml`) runs test, typecheck and lint on every push and pull request.
- **Deployment:** Vercel Git integration. Branches get preview deployments, and `main` deploys to production.

### Directory layout
```
app/(workspace)/
  page.tsx                       dashboard
  learn/page.tsx                 module list
  learn/[moduleId]/              generic routes (6 coming-soon modules)
  learn/tokenization/            dedicated routes: layout, page, experiment/, implement/
  learn/embeddings/              dedicated routes
  learn/positional-encoding/     dedicated routes (on branch)
content/                         typed data: modules, lessons, Implement lesson content, presets
  modules.ts                     module catalogue + availability flags (what is published)
  module-registry.ts             experiences, status, hrefs, prerequisites
  lessons/                       Learn lessons as typed blocks
  implement/<module>/            Implement lesson content + generated code snippets
lib/                             pure logic, no React
  tokenization/, tokenizer-course/
  embeddings/                    vector maths, similarity, lookup, table, training, positional, neighbours
  embeddings-course/             Implement lesson code, candidate implementations, tests, registry
  course/                        shared course types: tests, runners, exercises, grading
  positional/                    sinusoidal, learned, RoPE, position vectors, pipeline, method comparison
  positional-course/             Positional Encoding Implement candidates, tests, runners, registry
  visualization/                 renderer-neutral 3D/4D engine
components/
  learn/                         lesson renderer, module shell, route helpers
  experiments/<module>/          Experiment labs (client components)
  experiments/shared/            number field, matrix grid, vector canvas, URL-hash hook
  implement/shared/              course navigator, code block, quiz, progress, runner, tests, exercise
  implement/<module>/            Implement labs
  visualization/                 SVG renderer, orbit controls, camera controls
scripts/generate-code-snippets.mjs
```

### Key architecture decisions

1. **Content is data.**
   - Lessons are typed `LessonBlock` unions: paragraph, list, callout, definitions, tokens, table, flow, pipeline, formula, matrix, vectors and related. One generic renderer draws any lesson.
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

### Engineering rules followed
- No new dependencies without approval.
- No `Set`, `Map`, `WeakSet` or `WeakMap`.
- No `eval` or `new Function`.
- Read `AGENTS.md` and the Next.js docs bundled in `node_modules/next/dist/docs/` before changing Next code. This Next version differs from older training data.
- Never commit `.env` files or print secrets.
- Separate commits per milestone. Conventional commit messages.
- Verify every change with tests, typecheck, lint, a production build, and browser checks at three widths.

### Quality status
- **Checks:** 557 tests pass; typecheck and lint are clean; all 24 module routes return 200; unknown modules return a real 404.
- **Dev warnings:** none on any route in development.
- **Live site:** verified after each deploy.
- **Branch `feature/positional-encoding`:**
  - 801 tests pass; typecheck and lint are clean; the production build succeeds.
  - Browser checks of every Positional Encoding page found no overflow and no console errors at 1440, 834 and 390 px.
  - Not yet merged or deployed.

---

## 3. History (merged pull requests)
| PR | Contents |
|---|---|
| #1 | Foundation: app shell, dashboard, module catalogue, Learn module, Tokenization Visual Lab |
| #2 | Tokenization Implementation Lab (12 lessons), curriculum consistency |
| #3 | Embeddings Learn lesson, Experiment (lookup, matrix size, 2D similarity), Implement lesson 1 |
| #4 | Visualization engine, 3D/4D/tesseract explorers, Implement lessons 2–7, Learn → lab links |
| #5 | Per-module route bundles, removal of the Suspense dev warning, depth-sorting fix for 3D lines |

---

## 4. Known limitations and open decisions
- **Learners can't write their own code.** Implement exercises are "assemble" or "choose", not free coding. Real code entry would need a sandbox, for example a Web Worker with a restricted interpreter, which would likely mean a new dependency. This needs a product decision.
- **Progress is per visit.** No persistence: that would need localStorage or a backend.
- **Depth sorting is per piece, not per pixel.** That's fine for line art, but solid surfaces aren't supported.
- **6 modules have overview pages only on `main`** (5 once Module 3 is merged).
- **Positional Encoding examples are illustrative.**
  - Embeddings, queries, keys and W_Q/W_K are hand-made.
  - The learned tables are seeded random starting values, and nothing is trained.
  - The pipeline stops at attention scores; softmax and values belong to Self-Attention.

## 5. Suggested next steps
1. **Merge Module 3** (Positional Encoding) once reviewed.
2. **Self-Attention** (module 4): Q/K/V projections, scaled dot-product attention, softmax, masking. Reuse:
   - `lib/embeddings/vector-math.ts`: `softmax`, `dot`, `vectorTimesMatrix`
   - `lib/positional/pipeline.ts`: `projectRows`, `scoreMatrix`
   - `lib/positional/rope.ts`: `calculateAttentionScore`
   - the visualization engine
3. **Optional:** saving progress locally, and a decision on sandboxed free-form coding.

### How to add a module (checklist)
1. Content: `content/lessons/<id>.ts`, registered in `content/lessons/index.ts`.
2. Pure logic in `lib/<id>/` with tests.
3. Labs in `components/experiments/<id>/` and `components/implement/<id>/`. Implement code goes through `#region` snippets and `npm run snippets`.
4. A route folder `app/(workspace)/learn/<id>/`: `layout.tsx`, `page.tsx`, `experiment/page.tsx` and `implement/page.tsx`. Copy the Embeddings folder and add the ID to `DEDICATED_ROUTE_MODULES`.
5. Flip `availability` in `content/modules.ts`.
6. Run `npm test`, `npm run typecheck`, `npm run lint` and `npm run build`, then check in a browser.
