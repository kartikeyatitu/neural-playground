# Module experience standard

Every Neural Playground module offers three experiences. This document defines what a
**complete** module contains, records where each piece of module information lives, and
tracks current coverage. It is the target for future modules, not a description of what
already exists everywhere.

## Where module information lives (single source of truth)

| Information | Source | Used by |
| --- | --- | --- |
| Module ID, order and number | `MODULE_IDS` in `content/modules.ts` | URLs, sidebar, `/learn` hub, module header ("Module 01 of 08"), pager |
| Title, short description (`summary`), introduction, objectives | `MODULE_DETAILS` in `content/modules.ts` | Sidebar, dashboard cards, `/learn` hub, module header, page metadata, Learn page |
| Prerequisites | `prerequisites` in `content/modules.ts` | "Before you start" line on every Learn page |
| Experience availability | `availability` in `content/modules.ts`, read through `getExperienceStatus()` | Experience tabs and badges, next-step links, Experiment and Implement routes |
| What each experience is for | `MODULE_EXPERIENCES` in `content/module-registry.ts` | Next-step links, coming-soon messages, page metadata |
| Full Learn lesson | `content/lessons/<module>.ts`, registered in `content/lessons/index.ts` | Learn page |

Rules:

- Never repeat a module's title or description elsewhere; read it from `learningModules`.
- When a module gains an experience, change its `availability` and register the component
  in that experience's page (`app/(workspace)/learn/[moduleId]/<experience>/page.tsx`).
  A test fails if `availability.learn` disagrees with the lesson registry.
- Use coming-soon messages only for experiences whose `availability` is not set.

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
with its values in a table) and `check` (multiple-choice knowledge check). Sections may state an `objective`. Compute worked numbers from example data
rather than typing them, and label all illustrative values.

## Experiment: explore interactively

- [ ] Interactive controls with keyboard access
- [ ] Visual demonstrations
- [ ] Adjustable parameters
- [ ] Step-by-step execution (next, previous, play, reset)
- [ ] Intermediate outputs at every stage
- [ ] Explanations of results
- [ ] Educational limitations clearly identified (simplified data, hand-assigned values)

## Implement: build it yourself

- [ ] Concept explanation and problem statement
- [ ] Algorithm walkthrough
- [ ] Pseudocode
- [ ] TypeScript implementation, shown from the real source (`npm run snippets`)
- [ ] Code explanations of the important functions
- [ ] Execution output on the learner's own input
- [ ] Unit tests, run in the browser and by Vitest
- [ ] Exercises with tested solutions
- [ ] Time and space complexity

Implementations run as compiled code. Never evaluate learner-supplied code with `eval` or
`Function`; adding real code editing needs a sandbox and a separate decision.

## Current coverage

| Module | Learn | Experiment | Implement |
| --- | --- | --- | --- |
| 01 Tokenization | Lesson | Available | Available (12 lessons, on branch `feature/tokenization-implement`) |
| 02 Embeddings | Lesson | Available (lookup, matrix size, similarity; training and positions planned) | Available (1 lesson: vectors; 7 planned) |
| 03 Positional Encoding | Lesson (14 sections, with knowledge checks) | Available (6 explorers: order, sinusoidal matrix, frequencies, learned table, RoPE, compare) | Available (introduction and 10 lessons) |
| 04 Self-Attention | Lesson (15 sections in 5 chapters, with knowledge checks) | Available (6 explorers: projections, scores, scaling and softmax, heatmap and output, masks, pipeline) | Available (introduction and 15 lessons in 5 chapters) |
| 05 Multi-Head Attention | Overview | Upcoming | Upcoming |
| 06 Transformer Blocks | Overview | Upcoming | Upcoming |
| 07 Transformer Architectures | Overview | Upcoming | Upcoming |
| 08 LLM Inference | Overview | Upcoming | Upcoming |

### Gaps against this standard

- **Tokenization Learn** has no knowledge checks yet. Mathematical explanations do not apply.
- **Embeddings Learn** has no knowledge checks yet.
- **Embeddings Experiment** has three of its planned explorers; training and positional embeddings are not built yet.
- **Embeddings Implement** has one lesson; the course outline marks the other seven as planned.
- **Tokenization Implement** shows tested exercise solutions; learners cannot edit and run their own code.
- **Positional Encoding Implement** has no separate pseudocode or time-and-space-complexity sections; learners choose between tested implementations rather than editing code.
- **Self-Attention Implement**, like Positional Encoding, has learners choose between tested implementations rather than edit code; cost is covered in the last lesson, not per lesson.
- **Modules 05–08** have an overview only: introduction, prerequisites and objectives.
