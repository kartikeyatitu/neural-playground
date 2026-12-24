# Phase 02 · Model Integration M2: Prompt Studio frontend

**Status:** implemented on `feature/prompt-studio` (from `main` at `c3c037f`), 24 December 2026. **Not
merged;** awaiting independent review. No model is called, no provider SDK is installed, no API key or
environment variable is read, and no server route exists.

Design: the approved Figma file (frames 01–06). Architecture: `docs/model-integration-architecture.md` (§11).

## Commits

1. **M1 review corrections:** the two findings from the Vercel Agent review of PR #15.
2. **M2 Prompt Studio frontend.**
3. **PR #16 review fixes:** the two findings from the Vercel Agent review of this pull request (below).

## M1 review corrections

| Finding | Fix | Regression test |
| --- | --- | --- |
| With an `allowedEffort` that excludes a model's default level, omitting `settings.effort` let the disallowed default run | `checkPolicy` checks the effective effort (requested, or the model's default); new `effectiveEffort()` for the future adapter | `lib/llm/policy.test.ts`: "checks the effective effort…" and "resolves the effective effort…" |
| Exceptions from `prompt`, `decide` or check handlers escaped `runChain` as raw errors; a failing `prompt` handler was reported as a model failure | Handler calls are wrapped: `ChainError` with code `handler-failed`, the step id and `cause`; the prompt is built before the request starts | `lib/prompting/async-chain.test.ts`: "wraps errors thrown by prompt, decide and check handlers…" |

**Evidence that the tests catch the bugs.** The same two checks were run against `main` (`c3c037f`, before
the fixes) and **failed**:

- "expected true to be false" for the effort check;
- "expected ChainError: "a" failed … to match { code: 'handler-failed' }" for the handler check.

On this branch they **pass**.

## PR #16 review fixes

| Finding | Fix | Regression evidence |
| --- | --- | --- |
| `runChain` called the extracted `decide` handler without its receiver, so a handler written as a method using `this` failed with `handler-failed`; the same applied to check handlers | Handlers are called on their objects: `decide.call(h, …)` and `check.call(checks, …)` | New test "calls decide and check handlers with their object as `this`". It fails with `handler-failed` when the fix is reverted and passes with it |
| On mobile, Run switched to the Output tab and hid the focused button, so focus fell to the document body | After a run, if the focused control is hidden, focus moves to the Response heading (`tabIndex=-1`, visible ring) | Browser check: at 390 px, Enter on Run leaves focus on the "Response" heading; at 1440 px it stays on Run |

## What M2 adds

- **Route.** `/playground/prompt-studio`: a static page with a client island; the title is "Prompt Studio · Neural Playground".
- **Navigation.** An unnumbered "Prompt Studio" entry above "01 Prompt Fundamentals" in the sidebar, a Workspace card on the Learning Hub, and the header title.
  - Curriculum groups gain `workspaces`, kept in the import-free `content/workspaces.ts`.
  - Workspace links are **not prefetched** (see Performance).
- **Studio.** Desktop three panels, tablet two plus a modal settings drawer, and mobile tabs. It covers:
  - message editing;
  - registry-driven model settings;
  - request inspection;
  - not run, needs changes and not sent states;
  - the stale-result label.
  - Details: `docs/model-integration-architecture.md` §11.
- **Pure state.** `lib/studio/studio-state.ts` holds the reducer, `buildStudioRequest`, `evaluateRun` (`parseLlmRequest` → `checkLimits` → `checkPolicy`) and `deriveStudioView`.
  - `checkLimits` was extracted from `checkPolicy` so the Studio can show limit errors while execution is off.

## Verification

| Check | Result |
| --- | --- |
| `npm run test` | 2,151 tests in 117 files pass (2,131 after the M1 fixes, +19 for M2, +1 for the PR #16 review fix) |
| `npm run typecheck`, `npm run lint`, `git diff --check` | pass |
| `npm run snippets` | no generated file changes |
| `npm run build` | pass; `/playground/prompt-studio` and every existing page static (○) |
| Forbidden-construct scan of new code (`any`, `eval`, `Function`, `Map`, `Set`) | none |

**Browser, against the production build in headless Chrome:**

- **Studio, at 1440, 834 and 390 px:**
  - no overflow, no console errors, and no touch target under 40 px;
  - the expected panels at each width;
  - every interaction listed in the architecture document §11;
  - every Tab stop shows a focus ring (19 stops on desktop, 33 on mobile);
  - the layout checker reports 0 problems;
  - reduced motion: 0 animated elements.
- **Regression:** 108 page loads (36 routes at three widths) with no problems, and the Studio link on every sidebar.
  - 36 internal links return 200.
  - `/playground`, `/playground/unknown`, `/playground/Prompt-Studio`, `/api/llm/generate` and `/learn/unknown` return 404.

## Performance

**Method:** the same as earlier milestones.

- `main` (`c3c037f`, `git archive`) and this branch were built with identical dependencies and served with `next start`.
- Chrome loaded each route at 1440 × 900 with the cache disabled; values are decoded KB summed after 2.5 s.
- "Route JS" blocks RSC prefetch; "Total" includes background prefetch of linked routes.

**First measurement (regression found and fixed).**

- The sidebar's new Studio link is on every page, and Next.js prefetched the Studio's client code everywhere: +37.4 KB decoded (+10.8 KB gzip) on the total of every existing route.
- Fix: `prefetch={false}` on workspace links (`NavLink` and `ModuleCard` gained an opt-in `prefetch` prop). The trade-off is that the first click into the Studio fetches its code on demand.

**Final measurement:**

| Route | Route JS: main → branch | Total incl. prefetch: main → branch | gzip total |
| --- | --- | --- | --- |
| `/` | 461.1 → 461.4 | 475.0 → 475.3 | 142.5 → 142.7 |
| `/learn` | 461.1 → 461.4 | 475.0 → 475.3 | 142.5 → 142.7 |
| `/learn/prompting-techniques` | 475.0 → 475.3 | 650.3 → 650.6 | 198.6 → 198.6 |
| `/learn/llm-inference` | 502.3 → 502.6 | 821.8 → 822.1 | 247.2 → 247.3 |
| All 35 existing routes | at most +0.3 | at most +0.3 | at most +0.14 |
| `/playground/prompt-studio` | (404 on main: 448.0) → 498.5 | → 512.4 | → 153.3 |

- The +0.3 KB on existing routes is the header's workspace title lookup.
- The Studio's own code (about 50 KB decoded) loads only on its route.
- A first attempt at this measurement stalled because earlier QA scripts had left 17 headless Chrome tabs open. Those tabs were closed and the scripts now close their own; no figures come from the stalled run.

## Screenshots

Eight captures, in the session scratchpad (`m2-shots/`) (local QA artefacts, not committed):

- **Layouts:** `studio-1440`, `studio-834`, `studio-390`.
- **States:** `state-not-sent-1440`, `state-needs-changes-1440`, `state-drawer-834`, `state-mobile-output-390`, `state-mobile-settings-390`.

## Known limitations

- **No model execution.** Run validates only; the outcome is "Needs changes" or "Not sent". Streaming, cancellation and real responses arrive in M3–M5.
- **Figma differences.** They are listed in the architecture document §11: provider, temperature, effort, SYSTEM card moves, illustrative outputs and the preview label. The Figma file should be updated to match.
- **No draft handoff.** "Open in Prompt Studio" from the Experiments is planned for M6. The draft is not persisted: reloading resets it.
- **Narrow tabs.** On 390 px the inspector tab labels wrap onto two lines, though they stay within 40 px targets.
- **Tablet drawer.** The drawer stays open if the window is resized to desktop width while it is open.
- **Untested.** Screen readers, Safari, Firefox, touch devices and Lighthouse.
- **Editor diagnostics.** VS Code showed stale TypeScript diagnostics for `content/implement/prompting-techniques/lessons.ts` during this work. `tsc --noEmit` reports none; restarting the TS server clears them.

## Next milestone (after approval)

M3: a secure model execution backend:

- Next.js Route Handlers;
- server-side authorization with revocation;
- runtime validation;
- rate limiting and concurrency control;
- an LLM service;
- an injected test provider.

Still no provider SDK, no API keys and no live execution.
