# Phase 02 · Milestone 02: Prompting Techniques

**Status:** merged to `main` as PR #14 (`97e6c97`, 23 December 2026) and deployed to production by
Vercel's Git integration. The milestone was closed on 24 December 2026 by the four Implement lessons
listed under Checkpoint 4, on branch `feature/model-integration-foundation` (uncommitted at the time of
writing). Documentation PR #13 (closing Milestone 01) was left open as requested.

## Scope

In scope, and done: Prompt Engineering Module 03, Prompting Techniques, with Learn, Experiment and Implement.

Out of scope: real model API calls, streaming, API keys, authentication, databases, persistence and
workflow libraries. Model integration is planned separately in `docs/model-integration-architecture.md`.

## What was built

| Route | What it contains |
| --- | --- |
| `/learn/prompting-techniques` | 31 sections in 6 chapters, with 24 figures computed from `lib/prompting`. Topics: what a technique is, choosing by task, zero/one/few-shot, in-context learning, selecting, ordering and conflicting examples, example bias, role prompting, contrastive examples, explicit decision rules, delimiters and untrusted content, chain-of-thought (zero- and few-shot), verifiable working, decomposition, self-consistency, the limits of explanations, generate-and-verify, programmatic validation, critique and refinement, independent verification, prompt chaining, CoT versus chaining, workflows versus agents, comparing techniques |
| `/learn/prompting-techniques/experiment` | Eight explorers, each a URL-hash tab: A shot comparison, B role prompting, C contrastive examples (SCIM 2.0), D delimiters with a synthetic injection, E task decomposition, F generate and verify, G reasoning and self-consistency (prompts, sports-academy calculation, voting, arithmetic checks), H prompt chaining (workflow diagram, latency, routing, bounded refinement). G and H load on demand; their parts are addressed as `#reasoning.votes`, `#chaining.routing` and so on |
| `/learn/prompting-techniques/implement` | Introduction and 14 guided lessons; reference tests for every lesson run in the browser; 7 lessons run their code on learner input |

No model is called. Every sample output is written by hand and labelled; every validator is deterministic
TypeScript; every latency is a hypothetical input. Character counts are Unicode code points, not tokens.

## Checkpoint history

| Checkpoint | What changed |
| --- | --- |
| 1 | First version: 20 Learn sections, explorers A–F, 10 Implement lessons. The tables below the Architecture section were recorded at this point |
| 2 | Learn revised to 31 sections in 6 chapters. New pure libraries: `decision-rules.ts`, `reasoning.ts`, `chain-plan.ts` |
| 3 | Explorers G and H, with `academy.ts`, `workflow.ts`, `reasoning-state.ts`, `chaining-state.ts`; Learn sections link to the matching explorer part. Merged as PR #14 |
| 4 (closure) | Implement lessons 11–14: decision rules; reasoning prompts and answer extraction; self-consistency and arithmetic checks; async chains with an injected mock model (`async-chain.ts`, `mock-model.ts`) |

### Checkpoint 4: the async chain executor

`lib/prompting/async-chain.ts` runs the same `ChainStep` plans the Experiment draws, with `async`/`await`:

- **Injected model.** Every request goes through a `ModelFn = (request, signal) => Promise<string>` passed in by the caller. Tests and lessons pass `createMockModel` (`mock-model.ts`), which returns scripted, hand-written text per step and fails on any request it was not scripted for.
- **Concurrency.** Parallel groups use `Promise.all`; a shared `AbortController` cancels the remaining branches when one fails.
- **Routing and refinement.** Routes are decided by a classifier call (counted as a request) or a `decide` handler (code). Refine retries with the check's errors and stops at `maxAttempts`, which counts the first attempt.
- **Errors.** Every failure is a `ChainError` with a code (`invalid-plan`, `missing-handler`, `handler-failed`, `aborted`, `model-failed`, `no-route`, `exhausted`), the step id, and the original error as `cause`. Errors thrown by the caller's prompt, decide or check handlers are wrapped as `handler-failed` (a review fix). An invalid plan is rejected before any request.

`lib/prompting/async-chain.test.ts` (12 tests) uses Vitest fake timers to check that parallel branches overlap, that a failure cancels siblings, and that cancellation stops a run. The in-browser reference tests cover the synchronous parts only, because the course test runner is synchronous; the lesson says so.

## Architecture

### Registry and routes

- `content/modules.ts`:
  - `prompting-techniques` added to `MODULE_IDS` after `messages-and-roles`;
  - group `prompt-engineering`, prerequisite `messages-and-roles`;
  - "Prompting Techniques" removed from the group's `upcoming` list. The header reads "Prompt Engineering · Module 03 of 12".
- `app/(workspace)/learn/prompting-techniques/`: a dedicated route folder (layout, Learn page, `experiment/`, `implement/`), registered in `components/learn/module-route/dedicated-routes.ts`. All three pages prerender as static.

### Logic (`lib/prompting/`, no React)

| File | Responsibility |
| --- | --- |
| `demonstrations.ts` | `Demonstration`, `ShotTechnique`, `activeDemonstrations`, `shotTechnique`, `formatDemonstration`, `buildShotPrompt` (reuses `buildPrompt`), `normalizeForComparison` (NFC), `findDemonstrationIssues` (conflicting, duplicate, unknown label, single label, incomplete) |
| `personas.ts` | `composeRolePrompt`, `compareUnderPersonas`, `personaPlacements` (reuses Module 02's `createMessage`) |
| `contrastive.ts` | GOOD/AVOID formatting and checks (contradiction, missing explanation, one-sided set, incomplete) |
| `delimiters.ts` | `escapeXml` (five entities; characters XML 1.0 forbids become U+FFFD), `markdownFence`, `formatDelimited` (Markdown, XML-style, JSON), `findInjectionHints` (illustrative heuristic, not a defence) |
| `decomposition.ts` | `buildDecomposedPrompt` (single call), `planMultiCall` (conceptual chain; nothing executes) |
| `verify.ts` | `validateReadOnlySql` (teaching validator, not a parser), `validateJsonFields`, `validateLabel`, `buildCorrectionRequest`, `runGenerateVerify` (bounded) |
| `list-ops.ts` | Generic immutable `updateItem`, `removeItem`, `moveItem`, `positionOf` for any `T extends Identified` |
| `techniques-state.ts` | One reducer and derived view per explorer |

### Content and components

- `content/prompt-engineering/techniques-presets.ts`: every preset, with hand-written outputs:
  - tickets, including an ambiguous one;
  - four personas;
  - the SCIM 2.0 mappings (RFC 7643 / RFC 7644);
  - the synthetic injection document;
  - OpenAPI and SQL steps;
  - the generate-and-verify candidates.
- `content/prompt-engineering/techniques-figures.ts`: figure data computed from `lib/prompting`. The figures are drawn by six new kinds in `components/prompting/PromptingFigure.tsx`, which are Server Components.
- `components/experiments/prompting-techniques/`: the lab, a Client Component.
  - `TechniquesLab` (tabs and the six reducers) and `TechniquesExplorers`.
  - `ui.tsx`: the shared preview, issue list, segmented choice, item controls and the `useFocusAfterChange` hook.
- `components/implement/prompting-techniques/`: the Implement lab, using `GuidedLesson`, which gains an optional `runner` slot. The client wrappers bind the registry's tests and runners.
- `lib/prompting-course/techniques-registry.ts`: reference tests for all fourteen lessons, and seven runners.

### Data flow (shot comparison)

1. An editor change dispatches an action, for example `{ type: "toggle", id }`.
2. `shotReducer` returns new state, using `updateItem`, `moveItem` or `removeItem`. The mode buttons only change `enabled`.
3. `deriveShotView` selects the active examples and derives the technique with `shotTechnique`. It builds the current and zero-shot prompts with `buildShotPrompt`, counts characters with `textStats`, and runs `findDemonstrationIssues`.
4. The previews, label and issue list render from that view. Before a move, the focus target is recorded, and after the commit it is restored.

### Decisions

- **The technique is derived, never stored.** A stored label could disagree with the examples.
- **A generic list module instead of reusing `moveMessage`.** It serves three editors, and Milestone 02 code is unchanged.
- **The SQL check is a labelled teaching validator rather than a parser dependency.** The real guarantee is a read-only database role, as Module 01 teaches.
- **Hand-written candidate lists stand in for model attempts**, so the control flow is real and nothing is fabricated.
- **`GuidedLesson` gains an optional runner slot** rather than a new lesson layout.

## Dependencies

None added.

## Verification at Checkpoint 1 (local production builds)

The Checkpoint 3 and closure results are in the section after the JavaScript measurements.

| Check | Result |
| --- | --- |
| `npm run test` | exit 0: 1,972 tests in 104 files (1,914 in 101 on `main`, +58). New files: `lib/prompting/techniques.test.ts` (26), `lib/prompting/techniques-state.test.ts` (14), `content/prompt-engineering/techniques-figures.test.ts` (4); `lib/prompting-course/courses.test.ts` gained the third course and runner tests; registry and lesson suites now cover 11 modules |
| `npm run typecheck`, `npm run lint`, `git diff --check` (including new files) | exit 0 |
| `npm run snippets` | exit 0; writes the new `content/implement/prompting-techniques/code-snippets.generated.ts`; no existing generated file changes |
| `npm run build` | exit 0; 44 static pages; the three new routes are fully static (○) |
| Forbidden-construct scan (`any`, `eval`, `Function`, `Set`, `Map`) over changed files | no matches |

These browser checks used headless Chrome over CDP against `next start` on the final build:

- **Pages:** 35 routes at 1440, 834 and 390 px (105 page loads): no overflow, no console errors, no preview banners, no "coming soon" text. All 35 internal links return 200. `/learn/unknown`, `/learn/context-engineering`, `/learn/prompting-techniques/unknown` and `/learn/Prompting-Techniques` return 404.
- **Header:** "Prompt Engineering · Module 03 of 12" on all three new pages.
- **Learn page:** 10 figures (6 prompting figures, 4 tables), 2 SVGs, 9 knowledge-check questions.
- **Shots explorer:**
  - The mode buttons give zero-shot (0 active), one-shot (1) and few-shot (5).
  - The conflicting example is reported as an error.
  - Enter on "Move example 2 up" reorders the list and announces "Example 2 moved to position 1 of 6." Focus falls back to Down at the top.
  - With clipboard permission, Copy put exactly the previewed prompt on the clipboard.
- **Other explorers:**
  - Roles: the persona switch updates the prompt.
  - Contrastive: the contradiction error and the missing-explanation warning appear.
  - Delimiters: the XML keeps exactly one real `</document>`, with 4 phrases flagged. The JSON output parses, and Markdown begins with "## Instructions".
  - Decomposition: 5 planned calls for OpenAPI, 4 for SQL.
  - Verify: "Accepted on attempt 3". With the limit at 2: "Stopped after 2 attempts". The resume scenario is accepted on attempt 3.
- **Implement:** all 10 lessons pass their tests in the browser; 4 lessons show a runner.
- **Keyboard and motion:** 26/26 Tab stops through the shots explorer show a visible focus indicator. With reduced motion, 0 elements in the lab animate or transition.
- **Layout checker:** 0 problems on the Learn page, the Implement page (after shortening two lesson titles that widened the mobile lesson menu), all six explorer tabs, `/` and `/learn`, at the three widths.

Not performed: screen readers, Safari and Firefox, touch devices, Lighthouse.

## JavaScript measurements at Checkpoint 1

Same method as the Milestone 01 investigation. `main` (`d6b6741`, `git archive`) and this branch were built with `npm run build` from identical Next.js, config, lockfile and `node_modules`, and served with `next start`. Chrome loaded each route at 1440 × 900 with the cache disabled; values are decoded KB summed after 2.5 s. Two full runs loaded identical files and sizes. **Route JS** is measured with RSC prefetch requests blocked, which isolates the route's own JavaScript and its lazy chunks from background prefetching of linked routes. **Own entry** comes from each page's client reference manifest.

| Route | Own entry: main → branch | Route JS (prefetch blocked): main → branch | Total incl. prefetch: main → branch | Δ gzip |
| --- | --- | --- | --- | --- |
| `/` | 27.1 → 27.1 | 461.1 → 461.1 | 475.0 → 475.0 | -0.0 |
| `/learn` | 27.1 → 27.1 | 461.1 → 461.1 | 475.0 → 475.0 | -0.0 |
| `/learn/tokenization` | 40.9 → 40.9 | 501.5 → 501.5 | 646.2 → 646.2 | -0.0 |
| `/learn/tokenization/experiment` | 126.1 → 126.1 | 560.1 → 560.1 | 619.8 → 619.8 | -0.0 |
| `/learn/tokenization/implement` | 75.3 → 75.3 | 509.3 → 509.3 | 619.8 → 619.8 | -0.0 |
| `/learn/embeddings` | 40.9 → 40.9 | 475.0 → 475.0 | 622.5 → 622.5 | -0.0 |
| `/learn/embeddings/experiment` | 103.2 → 103.2 | 537.2 → 537.2 | 622.5 → 622.5 | -0.0 |
| `/learn/embeddings/implement` | 100.9 → 100.9 | 534.9 → 534.9 | 622.5 → 622.5 | -0.0 |
| `/learn/positional-encoding` | 40.9 → 40.9 | 475.0 → 475.0 | 643.6 → 643.6 | -0.0 |
| `/learn/positional-encoding/experiment` | 95.8 → 95.8 | 529.9 → 529.9 | 643.6 → 643.6 | -0.0 |
| `/learn/positional-encoding/implement` | 129.3 → 129.3 | 563.4 → 563.4 | 643.6 → 643.6 | -0.0 |
| `/learn/self-attention` | 40.9 → 40.9 | 475.0 → 475.0 | 681.9 → 681.9 | -0.0 |
| `/learn/self-attention/experiment` | 126.1 → 126.1 | 560.1 → 560.1 | 681.9 → 681.9 | -0.0 |
| `/learn/self-attention/implement` | 137.4 → 137.4 | 571.4 → 571.4 | 681.9 → 681.9 | -0.0 |
| `/learn/multi-head-attention` | 40.9 → 40.9 | 574.1 → 574.1 | 825.1 → 825.1 | -0.0 |
| `/learn/multi-head-attention/experiment` | 190.0 → 190.0 | 624.0 → 624.0 | 757.7 → 757.7 | -0.0 |
| `/learn/multi-head-attention/implement` | 149.3 → 149.3 | 583.4 → 583.4 | 757.7 → 757.7 | -0.0 |
| `/learn/transformer-blocks` | 40.9 → 40.9 | 502.3 → 502.3 | 739.4 → 739.4 | -0.0 |
| `/learn/transformer-blocks/experiment` | 152.2 → 152.2 | 586.2 → 586.2 | 712.1 → 712.1 | -0.0 |
| `/learn/transformer-blocks/implement` | 141.5 → 141.5 | 575.5 → 575.5 | 712.1 → 712.1 | -0.0 |
| `/learn/transformer-architectures` | 40.9 → 40.9 | 502.3 → 502.3 | 750.4 → 750.4 | -0.0 |
| `/learn/transformer-architectures/experiment` | 152.1 → 152.1 | 586.1 → 586.1 | 723.2 → 723.2 | -0.0 |
| `/learn/transformer-architectures/implement` | 152.7 → 152.7 | 586.7 → 586.7 | 723.2 → 723.2 | -0.0 |
| `/learn/llm-inference` | 40.9 → 40.9 | 502.3 → 502.3 | 821.8 → 821.8 | -0.0 |
| `/learn/llm-inference/experiment` | 173.0 → 173.0 | 607.0 → 607.0 | 794.6 → 794.6 | -0.0 |
| `/learn/llm-inference/implement` | 203.2 → 203.2 | 637.2 → 637.2 | 794.6 → 794.6 | -0.0 |
| `/learn/prompt-fundamentals` | 40.9 → 40.9 | 475.0 → 475.0 | 549.1 → 549.1 | -0.0 |
| `/learn/prompt-fundamentals/experiment` | 58.8 → 58.8 | 492.8 → 492.8 | 549.1 → 549.1 | -0.0 |
| `/learn/prompt-fundamentals/implement` | 71.9 → 71.9 | 505.9 → 505.9 | 549.1 → 549.1 | -0.0 |
| `/learn/messages-and-roles` | 40.9 → 40.9 | 475.0 → 475.0 | 551.1 → 551.0 | -0.0 |
| `/learn/messages-and-roles/experiment` | 60.8 → 60.8 | 494.8 → 494.8 | 551.1 → 551.0 | -0.0 |
| `/learn/messages-and-roles/implement` | 71.9 → 71.9 | 505.9 → 505.9 | 551.1 → 551.0 | -0.0 |
| `/learn/prompting-techniques` | 0.0 → 40.9 | 475.0 → 475.0 | 475.0 → 596.5 | +37.3 |
| `/learn/prompting-techniques/experiment` | 0.0 → 96.9 | 475.0 → 531.0 | 475.0 → 596.5 | +37.3 |
| `/learn/prompting-techniques/implement` | 0.0 → 81.6 | 475.0 → 515.7 | 475.0 → 596.5 | +37.3 |

**Result:**

- Every existing route is unchanged in every column (within 0.1 KB). The accepted prefetching trade-off from Milestone 01 did not grow, so it was not reopened.
- On `main` the three new routes were the 404 page. On this branch:
  - Route JS is 475.0 KB (Learn; the figures are Server Components), 531.0 KB (Experiment) and 515.7 KB (Implement).
  - With tab prefetching, each page loads 596.5 KB (+37.3 KB gzip over the shell).

## Verification after Checkpoints 3 and 4

- **Checkpoint 3 (before PR #14):**
  - Tests: 2,063 in 111 files; typecheck, lint, snippets, build and `git diff --check` passed.
  - Browser: the 8 G and H parts were loaded at 3 widths with no overflow or console errors, and every interaction was exercised. A full regression over 35 routes at 3 widths was clean. The layout checker found 0 problems.
  - JavaScript: route JS was 475.0 KB for Learn, 564.7 KB for Experiment (G and H on demand; 595.8 KB if loaded eagerly) and 516.9 KB for Implement. All 32 other routes were unchanged.
- **Closure (Checkpoint 4):** see `docs/model-integration-architecture.md`, "Milestone closure", for the results on this branch.

## Known limitations

- Techniques are compared as prompts, never as measured model outputs. Accuracy comparisons need model calls and belong to the Evaluations module.
- The injection highlighter is a short pattern list, and the SQL validator is a teaching check; neither is a defence.
- Explorer H describes workflows; the Implement executor runs them only against a scripted mock model.
- Character counts are code points; composed emoji count as several.
- Learn and lab pages of Modules 04–08 still prefetch extra JavaScript for their tabs (the accepted trade-off from Milestone 01).

## Next steps

1. Decide on PR #13 (still open; its docs now conflict with `main`).
2. Model integration: proposed in `docs/model-integration-architecture.md`, awaiting approval.
