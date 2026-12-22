# Phase 02 · Milestone 01: Prompt Engineering foundation

**Status: complete and live.** Implemented and stabilized on `feature/prompt-engineering-foundation`
(branched from `main` at `69260df`), committed as `9d2ff1a`, merged in PR #12 as `d6b6741` and deployed to
production on 22 December 2026. GitHub CI (test, typecheck, lint) and the Vercel preview and production
deployments passed. On production, all 30 module routes, `/` and `/learn` return 200, and `/learn/unknown` and
`/learn/rag-pipelines` return 404. The new pages serve their module headers and both builders, and `/learn`
lists Phases 01–05. The full browser QA described below ran on the identical local production build
before merging; it was not repeated on production.
Recorded 22 December 2026.

## Scope

In scope, and done:

- Curriculum groups (five phases) in the existing registry, shown in the sidebar, dashboard and `/learn`.
- Two new modules in the Prompt Engineering group, each with Learn, Experiment and Implement:
  **Prompt Fundamentals** and **Messages and Roles**.

Out of scope, and not started: real model API calls, streaming, databases, authentication, any other
Prompt Engineering module, and Phases 03–05. Their topics appear only as labelled, unlinked "upcoming" entries.

## What was built

| Route | What it contains |
| --- | --- |
| `/learn/prompt-fundamentals` | 15 sections in 3 chapters, 3 prompt figures plus a prompt-to-model flow and 2 tables, 7 knowledge-check questions |
| `/learn/prompt-fundamentals/experiment` | Prompt Builder: 6 components with Include switches, 3 presets (SQL, resume extraction, ticket classification), live preview, counts, validation, Copy and Reset; ablation comparison of the complete and modified prompts with "what is left open" notes |
| `/learn/prompt-fundamentals/implement` | Introduction + 6 guided lessons, 28 reference tests run in the browser |
| `/learn/messages-and-roles` | 12 sections in 3 chapters, 5 figures, 1 table, 7 knowledge-check questions |
| `/learn/messages-and-roles/experiment` | Message Builder: add, edit, change role, remove and reorder messages (keyboard-accessible buttons), tool call IDs, include/exclude history, educational JSON with Copy, validation, with-versus-without-history comparison |
| `/learn/messages-and-roles/implement` | Introduction + 6 guided lessons, 19 reference tests run in the browser |

No model is called anywhere. No model response, token count, cost or latency is shown. Assistant turns in
the example conversation are written by hand and labelled as such. Character counts are Unicode code points
and are labelled "not tokens".

## Architecture

### Curriculum registry (`content/modules.ts`, `content/module-registry.ts`)

- `CURRICULUM_GROUP_IDS` and `CURRICULUM_GROUPS`: five groups, each with a title, summary and `upcoming`
  topic titles.
- Every module now has a `group`. `LearningModule` gains `groupOrder`, its number within the group.
- `order` (the position in the whole path) still drives prerequisites and previous/next. The pager
  therefore continues from LLM Inference to Prompt Fundamentals.
- `getCurriculumGroups()`, `getCurriculumGroup()` and `moduleNumberLabel()` derive each group's
  modules, total (built + upcoming) and status.
- **Decision: upcoming topics are plain strings, not `ModuleId`s.** They never get routes, so
  `/learn/rag-pipelines` returns the existing 404. No placeholder pages exist that could be mistaken for
  content. The alternative, adding every future topic as an overview module, would have produced about
  30 near-empty routes with invented objectives.
- **Display numbering is per group:** "LLM Fundamentals · Module 03 of 08" and
  "Prompt Engineering · Module 01 of 12". The total includes upcoming topics, so it is a plan, not a count
  of finished work.

### Shell (`components/layout/Sidebar.tsx`, `app/(workspace)/learn/page.tsx`, `components/dashboard/CurriculumOverview.tsx`)

- **Sidebar:** each group is a native `<details>` disclosure. Groups with built modules start open,
  so the active module (`aria-current="page"`) is visible. The sidebar stays a Server Component with no
  added client JavaScript.
- **`/learn`:** one section per phase, with module cards and dashed "upcoming" chips that are never links.
- **Dashboard:** a curriculum overview with one card per phase. The progress bar's total is now
  10 modules and still honestly shows 0, because progress tracking does not exist.

### Logic (`lib/prompting/`)

| File | Responsibility |
| --- | --- |
| `prompt-builder.ts` | Section ids and headings, `PromptConfig`, `normalizeContent`, `promptSections`, `renderSection`, `buildPrompt`, `textStats`, `validatePrompt`, `partitionSections`, `ablatePrompt`, `SECTION_PURPOSE` |
| `messages.ts` | `MessageRole`, the `ChatMessage` discriminated union, `createMessage`, `messageId`, immutable `editContent` / `changeRole` / `setToolCallId` / `removeMessage` / `moveMessage`, `requestMessages`, `contentCharacters`, `validateMessages`, `toRequestBody`, `serializeRequest` |
| `prompt-builder-state.ts` | The Prompt Builder reducer (`edit`, `toggle`, `preset`, `reset`) and `deriveView` |
| `message-builder-state.ts` | The Message Builder reducer (`add`, `edit`, `role`, `toolCallId`, `remove`, `move`, `history`, `reset`), screen-reader announcements and `deriveMessageView` |

All of these are pure and framework-free, so they are unit-tested directly. The reducers live in `lib/`
rather than beside the components, so the Implement test registry (`lib/prompting-course/registry.ts`)
can use them without `lib/` importing from `components/`.

### Content and components

- `content/prompt-engineering/`:
  - `prompt-presets.ts` holds the three presets and their ablation notes. The SQL example is exactly as specified.
  - `conversation.ts` holds the specified conversation.
  - `figure-types.ts` and `lesson-figures.ts` hold the figure data, computed from `lib/prompting`.
- **Learn figures:** `components/prompting/PromptingFigure.tsx` renders the new `prompting` lesson block.
  It is a Server Component, so the 8 figure kinds add no client JavaScript.
- **Colours:** `components/prompting/palette.ts` defines one semantic colour per prompt component and per
  message role. Every coloured element is also named in text.
- **Builders:** `components/experiments/prompt-fundamentals/PromptBuilderLab.tsx` and
  `components/experiments/messages-and-roles/MessageBuilderLab.tsx` are the only new Client Components.
  Each keeps its state in `useReducer` and derives everything else.
- **Implement layout:** `components/implement/shared/GuidedLesson.tsx` is a new guided-lesson layout
  (`GuidedLessonContent` in `content/implement/types.ts`) for courses without tensors or formulas. It
  contains:
  - real code (from `npm run snippets`) and a line-by-line walkthrough;
  - the data flow and a worked example computed by the code;
  - JS/TS/React concepts, complexity (time, auxiliary and total space) and alternatives;
  - runnable tests, exercises with hints and solutions, mistakes and a quiz.

### Data flow (Prompt Builder)

1. A keystroke fires a textarea's `onChange`.
2. The handler dispatches `{ type: "edit", id, text }`, and `promptBuilderReducer` returns new state.
3. React re-renders. `deriveView(state)` calls `buildPrompt`, `textStats`, `validatePrompt` and `ablatePrompt`.
4. The preview, counts, issues and comparison render from that view. Copy writes `view.prompt` with
   `navigator.clipboard.writeText` and shows "Copied" or "Copy failed".

### Data flow (Message Builder)

1. A button or field dispatches an action, and `messageBuilderReducer` returns new state with a new
   announcement.
2. `deriveMessageView` selects the request with `requestMessages(messages, includeHistory)`, then
   serialises, counts and validates it.
3. After a move or removal, a ref records where focus should go. An effect without a dependency list
   restores it after the commit, falling back to the partner button when the pressed one becomes disabled.
4. A polite live region reads the announcement.

## Dependencies

None added. `package.json` is unchanged.

## Verification (local production build of this branch)

| Check | Result |
| --- | --- |
| `npm run test` | exit 0: 1,914 tests in 101 files after the stabilization pass (1,814 in 94 on `69260df`). At first implementation there were 1,900; 74 of those were in 7 new files: prompt builder 14, messages 17, builder reducers 14 (7 each), course registries and snippet freshness 12, curriculum groups 10, lesson figures 7. The other 12 come from existing suites (lesson consistency and others) that now also run over the two new lessons |
| `npm run typecheck`, `npm run lint`, `git diff --check` (including new files) | exit 0 |
| `npm run snippets` | exit 0; only the two new generated files change |
| `npm run build` | exit 0; 41 static pages; all six new routes are fully static (○) |

These browser checks used headless Chrome over CDP against `next start` on the same build:

- **Pages:** 32 routes at 1440, 834 and 390 px, 96 page loads. There was no horizontal overflow, no console error, no development-preview banner and no "coming soon" text.
- **Headers:** each page showed the expected group and module number, and the sidebar marked the current module.
- **Links and 404s:** all 32 internal link targets return 200. `/learn/unknown`, `/learn/rag-pipelines`, `/learn/prompting-techniques`, `/learn/Prompt-Fundamentals` and `/learn/prompt-fundamentals/unknown` return 404.
- **Layout:** `scripts/check-figure-layout.mjs` was run on all 30 module pages at the three widths. There were 0 problems everywhere except `/learn/positional-encoding` at 390 px, where 30 `svg-text` findings come from the shared `series` chart. That issue was recorded before this milestone and is unchanged by it.
- **Prompt Builder:**
  - Switching off CONSTRAINTS removes it from the preview (241 → 163 characters) and lists it as removed, with its note.
  - A whitespace-only task produces the "no task" error.
  - The resume preset loads, and Reset restores it.
  - With clipboard permission, Copy put exactly 241 code points on the clipboard. In an unfocused automated tab it correctly showed "Copy failed".
- **Message Builder:**
  - Enter and Space on the move buttons reorder messages.
  - Focus stays on the pressed button, and moves to its partner at either end.
  - Each move is announced ("Message 3 moved to position 2 of 4.").
  - Excluding history sends 2 of 4 messages and drops the salary instruction.
  - Adding a tool message focuses its content and shows the call ID field. Removing it moves focus to a neighbour.
  - Copy JSON matched the displayed JSON exactly.
- **Implement:** "Run tests" passes in every lesson: 28/28 and 19/19.
- **Keyboard:** all 24 Tab stops through the Message Builder showed a visible focus indicator.
- **Reduced motion:** nothing new animates. The new sidebar chevrons have `motion-reduce:transition-none` (computed property `none`). The table-of-contents chevron still transitions; it predates this milestone.

### JavaScript investigation (stabilization pass)

**Method:**
- `69260df` (exported with `git archive`) and this branch were each built with `npm run build`.
  Both used the same `node_modules` (a copy), the same Next.js 16.4.6, `next.config.ts` and lockfile, and Node 26.13.1.
- Each was served with `next start` on its own port.
- Headless Chrome over CDP loaded every route at 1440 × 900 with the browser cache disabled.
  After 2.5 s it summed every JavaScript resource: decoded (uncompressed) and encoded (gzip, as served by `next start`).
- Two full runs loaded identical files and sizes.
- Evidence came from the client reference manifests (`.next/server/app/**/page_client-reference-manifest.js`),
  the generated chunks (module IDs read from each chunk's registration), `next analyze --output` /
  `next analyze export`, and a control run with RSC prefetch requests blocked.

**Findings:**

1. **Each page's own JavaScript is unchanged.** On every one of the 26 existing routes, the JavaScript
   its manifest lists for the page is the same size as in the baseline (within 0.2 KB). The lazy
   (`React.lazy`) figure-kit chunk lists are also identical.
2. **The whole difference is prefetched JavaScript for linked routes.** With RSC prefetch requests
   blocked, every measured route is identical in both builds (Δ 0.0 KB). Without blocking, the Learn page
   prefetches its Experiment and Implement tabs (`<Link>` with Partial Prefetching), and the browser
   downloads and registers those routes' client chunks as `<script>` tags.
3. **Why the prefetched bytes grew.**
   - In the baseline, one chunk (`0et0xj05fz9a_.js`, 29 KB) held the shared lesson-shell client
     modules: `AttentionMap`, `TokenFocus`, `KnowledgeCheck`, `ActiveTableOfContents` and the three
     figure views. All ten Experiment and Implement pages of Modules 04–08 shared it, so prefetching
     both tabs fetched it once.
   - The new Prompt Engineering Implement pages also use the shared Implement UI: `CourseNavigator`,
     `CourseProgressProvider`, `CopyButton` and `KnowledgeCheck`, which `GuidedLesson` and
     `components/implement/*/…ImplementLab.tsx` import. That changes which routes share each module.
     Turbopack groups shared modules into chunks by that set, so it now emits:
     - `2bl8j9m5_u0x1.js` for the Experiment pages (the same 24 modules as before);
     - `1t9ozbewgu1of.js` for the Implement pages, which repackages those shell modules together with
       `CodeTrace`, `CopyButton`, `CourseNavigator` and `CourseProgressProvider`;
     - `0yc1vr0_1y9cs.js`, a re-split of the Multi-Head figure helpers.
   - A Learn page that prefetches both tabs now downloads the shell modules twice, in two files.
     Transformer Architectures also lost a chunk its two tabs used to share (`3-j_7yhp6kaq1.js`), hence +63 KB.
4. **The scratch builds agree.** Removing the two new route folders, or stubbing both labs, restores the
   baseline sizes. Stubbing only one kind of lab does not.
5. **Not caused by:**
   - barrel exports (there are none);
   - curriculum registry code (the shell's entry JS is unchanged);
   - Server Component imports: `LessonBlock` → `PromptingFigure` stays on the server, and no strings
     from this milestone appear in any existing page's chunks;
   - the snippet infrastructure (build-time only).

**Before and after** (decoded KB / gzip KB; Δ). Every existing route is listed:

| Route | Baseline `69260df` | This branch | Δ decoded | Δ gzip |
| --- | --- | --- | --- | --- |
| `/` | 475.0 / 142.5 | 475.0 / 142.5 | +0.0 | +0.0 |
| `/learn` | 475.0 / 142.5 | 475.0 / 142.5 | +0.0 | +0.0 |
| `/learn/tokenization` | 646.2 / 194.8 | 646.2 / 194.8 | +0.0 | +0.0 |
| `/learn/tokenization/experiment` | 619.7 / 187.0 | 619.8 / 187.0 | +0.0 | +0.0 |
| `/learn/tokenization/implement` | 619.7 / 187.0 | 619.8 / 187.0 | +0.0 | +0.0 |
| `/learn/embeddings` | 622.5 / 188.6 | 622.5 / 188.6 | +0.0 | +0.0 |
| `/learn/embeddings/experiment` | 622.5 / 188.6 | 622.5 / 188.6 | +0.0 | +0.0 |
| `/learn/embeddings/implement` | 622.5 / 188.6 | 622.5 / 188.6 | +0.0 | +0.0 |
| `/learn/positional-encoding` | 643.6 / 193.6 | 643.6 / 193.6 | +0.0 | +0.0 |
| `/learn/positional-encoding/experiment` | 643.6 / 193.6 | 643.6 / 193.6 | +0.0 | +0.0 |
| `/learn/positional-encoding/implement` | 643.6 / 193.6 | 643.6 / 193.6 | +0.0 | +0.0 |
| `/learn/self-attention` | 652.5 / 192.9 | 681.9 / 201.6 | +29.4 | +8.7 |
| `/learn/self-attention/experiment` | 652.5 / 192.9 | 681.9 / 201.6 | +29.4 | +8.7 |
| `/learn/self-attention/implement` | 652.5 / 192.9 | 681.9 / 201.6 | +29.4 | +8.7 |
| `/learn/multi-head-attention` | 827.5 / 245.0 | 825.1 / 243.6 | -2.4 | -1.4 |
| `/learn/multi-head-attention/experiment` | 728.3 / 216.4 | 757.7 / 225.5 | +29.4 | +9.1 |
| `/learn/multi-head-attention/implement` | 728.3 / 216.4 | 757.7 / 225.5 | +29.4 | +9.1 |
| `/learn/transformer-blocks` | 710.0 / 212.3 | 739.4 / 221.5 | +29.4 | +9.2 |
| `/learn/transformer-blocks/experiment` | 682.7 / 204.7 | 712.1 / 213.9 | +29.4 | +9.2 |
| `/learn/transformer-blocks/implement` | 682.7 / 204.7 | 712.1 / 213.9 | +29.4 | +9.2 |
| `/learn/transformer-architectures` | 687.0 / 204.6 | 750.4 / 225.0 | +63.5 | +20.4 |
| `/learn/transformer-architectures/experiment` | 659.7 / 197.0 | 723.2 / 217.4 | +63.5 | +20.4 |
| `/learn/transformer-architectures/implement` | 659.7 / 197.0 | 723.2 / 217.4 | +63.5 | +20.4 |
| `/learn/llm-inference` | 792.4 / 238.5 | 821.8 / 247.2 | +29.5 | +8.7 |
| `/learn/llm-inference/experiment` | 765.1 / 230.9 | 794.6 / 239.6 | +29.5 | +8.7 |
| `/learn/llm-inference/implement` | 765.1 / 230.9 | 794.6 / 239.6 | +29.5 | +8.7 |
| `/learn/prompt-fundamentals` | 475.0 / 142.5 | 549.1 / 166.5 | +74.1 | +24.0 |
| `/learn/prompt-fundamentals/experiment` | 475.0 / 142.5 | 549.1 / 166.5 | +74.1 | +24.0 |
| `/learn/prompt-fundamentals/implement` | 475.0 / 142.5 | 549.1 / 166.5 | +74.1 | +24.0 |
| `/learn/messages-and-roles` | 475.0 / 142.5 | 551.1 / 167.0 | +76.1 | +24.5 |
| `/learn/messages-and-roles/experiment` | 475.0 / 142.5 | 551.1 / 167.0 | +76.1 | +24.5 |
| `/learn/messages-and-roles/implement` | 475.0 / 142.5 | 551.1 / 167.0 | +76.1 | +24.5 |

The prompt-fundamentals and messages-and-roles baselines are the 404 page, because those routes did not
exist yet.

**Resolution.** The extra bytes are background prefetches of sibling routes, at +8.7–20.4 KB gzip. Each
page's own JavaScript and what it runs are unchanged, and navigating to a tab afterwards needs no further
JavaScript. Next.js 16.4.6 exposes no supported setting that controls how Turbopack groups client
JavaScript (`cssChunking` covers CSS only). The application-level options are:

- Stop the new Implement labs reusing the shared course components. This duplicates code and undoes
  the shared standard.
- Import the course UI in every module layout. Every first page load gets heavier.
- Disable prefetching on the Experiment and Implement tabs. Navigation gets slower.

Each costs more than it saves, so none was applied. The regression is documented and accepted.
`next analyze` and the manifests make it straightforward to re-measure after a Next.js upgrade.

### Not verified

- Screen readers (VoiceOver, NVDA) were not tested.
- Touch devices were not tested; only emulated widths were checked.
- Safari and Firefox were not tested. `field-sizing: content`, which lets the editors grow with their text, is unsupported in some browsers, which fall back to fixed `rows`.
- Lighthouse and Core Web Vitals were not measured.
- Provider message formats were partly checked with a web fetch of each provider's API reference. Only part
  of each long page was read verbatim. Confirmed:
  - OpenAI's `developer` and `tool` roles and `tool_call_id`;
  - Anthropic's top-level `system` field and `tool_result` blocks with `tool_use_id` in a user message;
  - Gemini's `user`/`model` roles and its `systemInstruction` field.

  Gemini's exact placement of that field was not confirmed verbatim. Anthropic's schema also lists a `system`
  role inside `messages`. The lesson states these only as examples and tells learners to check current
  documentation.

## Stabilization pass (22 December 2026)

Source review changes:

- **Duplicate tool-call IDs:** `validateMessages` now warns when two tool results answer the same call ID (`duplicate-tool-call-id`).
- **Removal announcements** now include the count left ("Message 1 removed. 3 messages left."), so
  screen readers read consecutive removals.
- **Provider wording:** the claim that no provider accepts the JSON unchanged is qualified everywhere (library comment, lab
  note, Learn quiz, experience standard). A text-only subset may coincide with one provider's `messages`
  shape, but it is never a complete request, and `toolCallId` is not any provider's field name. The
  Anthropic sentence now says the application *sends* tool results inside a user message.
- **Selection rule documented:** `requestMessages` keeps all system and developer messages and drops trailing tool results when history is excluded.
- **Edge-case tests added:**
  - empty conversations;
  - no user message;
  - multiple and late instructions;
  - trailing and disconnected tool results;
  - parallel tool results;
  - whitespace content;
  - grapheme clusters: 👨‍👩‍👧 is 5 code points, and `e` followed by a combining accent is 2;
  - all-excluded prompts;
  - unknown-ID actions;
  - removing every message;
  - focus after removing the last message, which moves to "Add message" (browser-checked).

## Known limitations

- Prompt ablation stops at constructing prompts. Measuring outcomes needs model calls, which belong to a later milestone.
- The JSON is educational, not a complete request for any provider.
- Without history, trailing tool results are dropped together with the other history (the module's teaching definition); real tool loops keep each call with its result.
- Counts are code points: composed emoji and combining accents count as several.
- Learn pages of Modules 04–08 prefetch 8.7–20.4 KB (gzip) more JavaScript for their tabs (see the investigation above).
- Character counts are not token counts.
- Progress is not saved.
- The Prompt Engineering group's total, "of 12", counts ten topics that are not built.

## Next steps (recommended)

1. **Done:** reviewed, merged (PR #12, `d6b6741`) and deployed.
2. **Re-measure prefetched JavaScript after the next Next.js upgrade** using the method above. Revisit if a
   supported client-chunking option appears.
3. **Next milestone: Prompting Techniques** (few-shot, chain-of-thought and its limits, decomposition).
   It can still run without a model, or it can start the approved model-integration track.
