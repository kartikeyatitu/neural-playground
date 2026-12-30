# Neural Playground

An interactive course on how large language models work and how to engineer applications with them:
from raw text to generated tokens, then prompts, retrieval and agents. Every idea is taught three ways:
read it, manipulate it, and implement it.

**Live:** https://neural-playground-self.vercel.app

**Status:** V1 (Phase 01, LLM Fundamentals) is complete and live: 8 modules, 24 experiences.
Phase 02, Milestone 01 (curriculum groups, Prompt Fundamentals, Messages and Roles) is implemented on
`feature/prompt-engineering-foundation` and **not yet merged or deployed**; see
[`docs/phase-02-milestone-01-report.md`](docs/phase-02-milestone-01-report.md).
Phase 02, Milestone 02 (Prompting Techniques) is implemented on `feature/prompting-techniques` and **not
yet merged or deployed**; see [`docs/phase-02-milestone-02-report.md`](docs/phase-02-milestone-02-report.md).

## Curriculum

The curriculum is organised in five phases (curriculum groups). Only built modules have routes;
planned topics are listed as upcoming.

| Phase | Group | Status |
|---|---|---|
| 01 | LLM Fundamentals | 8 modules, live |
| 02 | Prompt Engineering | Prompt Fundamentals and Messages and Roles (Milestone 01); Prompting Techniques (Milestone 02, feature branch). Upcoming: Context Engineering, Model Parameters, Structured Outputs, Prompt Templates, Prompt Chaining, Model Comparison, Evaluations, Prompt Versioning and Optimization, Security and Reliability |
| 03 | RAG and Retrieval | Upcoming |
| 04 | Agentic AI and MCP | Upcoming |
| 05 | Practical AI Projects | Upcoming |

### Phase 01: LLM Fundamentals

| # | Module | Learn | Experiment | Implement |
|---|---|---|---|---|
| 01 | Tokenization | lesson | visual lab | 12 lessons |
| 02 | Embeddings | 12 sections | 6 explorers | 7 lessons |
| 03 | Positional Encoding | 14 sections | 6 explorers | 10 lessons |
| 04 | Self-Attention | 15 sections | 6 explorers | 15 lessons |
| 05 | Multi-Head Attention | 14 sections | 6 explorers | 12 lessons |
| 06 | Transformer Blocks | 14 sections | 6 explorers | 12 lessons |
| 07 | Transformer Architectures | 12 sections | 6 explorers | 10 lessons |
| 08 | LLM Inference | 15 sections | 7 explorers | 12 lessons |

### Phase 02: Prompt Engineering

| # | Module | Learn | Experiment | Implement |
|---|---|---|---|---|
| 01 | Prompt Fundamentals | 15 sections | Prompt Builder and ablation | 6 lessons |
| 02 | Messages and Roles | 12 sections | Message Builder | 6 lessons |
| 03 | Prompting Techniques | 31 sections | 8 explorers | 14 lessons |

Prompt Engineering also has an unnumbered workspace, the **Prompt Studio** (`/playground/prompt-studio`):
build a provider-neutral model request, check it against the model capability registry and the server
limits, and inspect the exact request JSON. See `docs/phase-02-prompt-studio-report.md`.

Behind it sits a secure execution backend (`POST /api/llm/generate`, `/api/llm/session`) with
server-only configuration, signed access-code sessions, request guards, one request deadline, rate
limits, concurrency leases and a provider interface (`docs/phase-02-m3-secure-backend-report.md`). An
Anthropic adapter built on the official `@anthropic-ai/sdk` runs non-streaming requests and reports the
provider's actual token usage and the measured duration
(`docs/phase-02-m4-anthropic-integration-report.md`). It runs only when `LLM_ENABLED=true`,
`LLM_PROVIDER=anthropic` and a server-only `ANTHROPIC_API_KEY` are all set, never on preview deployments.
Execution is disabled in every deployment. It was activated once for the M4B controlled experiment on 2026-12-28 and then switched off again. Activation follows
`docs/phase-02-m4b-activation-report.md`; while execution is available, the Studio offers only the models,
effort levels and output cap the server publishes. Streaming (M5, `docs/phase-02-m5-streaming-report.md`) adds
Server-Sent Events from the same endpoint when `LLM_STREAMING_ENABLED=true`; it is off by default. Settings are documented in
`.env.example` (placeholders only).

No model is called: the builders construct prompts and message lists deterministically in the browser, and
no responses, token counts, costs or latencies are shown.

- **Learn:** a written lesson with original figures computed from the module's library, and knowledge checks.
- **Experiment:** interactive explorers where learners change inputs and see the real computation respond.
- **Implement:** a TypeScript course showing the real library source, with code traces, runners for typed
  input, reference tests, and "find the correct implementation" exercises.

## Deliberate simplifications

This is a teaching tool, not a framework. Data is small enough to print, one sequence is processed at a
time with 64-bit numbers, and nothing is trained. Weights are hand-made or generated from fixed seeds and
labelled as such; Modules 07–08 run a synthetic, untrained model whose generated words are meaningless.
Cost and latency figures are illustrative estimates, not benchmarks. Learners choose between compiled
implementations; no learner-typed code is ever evaluated.

## Technology

- Next.js 16 (App Router, Cache Components), React 19, strict TypeScript, Tailwind CSS 4, Vitest.
- Runtime dependencies: only `next`, `react` and `react-dom`. No backend, database or model API; everything runs in the browser.
- All mathematics lives in pure, tested libraries under `lib/`; components only render.
- Deployed on Vercel from `main`.

## Development

```bash
npm install
npm run dev          # http://localhost:3000
npm run test         # Vitest
npm run typecheck    # route types + tsc
npm run lint
npm run build
npm run snippets     # regenerate Implement code snippets after changing a #region in lib/
```

Read `AGENTS.md` before changing Next.js code: this Next.js version differs from older documentation.

## Documentation

- [`docs/project-report.md`](docs/project-report.md): product, roadmap, architecture, quality status and backlog.
- [`docs/phase-02-milestone-01-report.md`](docs/phase-02-milestone-01-report.md): Prompt Engineering foundation milestone, with source references and verification.
- [`docs/phase-02-milestone-02-report.md`](docs/phase-02-milestone-02-report.md): Prompting Techniques milestone, with source references, bundle measurements and verification.
- [`docs/module-experience-standard.md`](docs/module-experience-standard.md): what a complete module contains.
- [`docs/visual-gap-audit.md`](docs/visual-gap-audit.md): visual audit of all eight modules.
- [`docs/image-asset-requests.md`](docs/image-asset-requests.md): pending raster artwork requests.
- [`docs/v1-stabilization-report.md`](docs/v1-stabilization-report.md): inference sampling fixes after the V1 release.
