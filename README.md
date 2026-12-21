# Neural Playground

An interactive course on how large language models and Transformers work, from raw text to
generated tokens. Every idea is taught three ways: read it, manipulate it, and implement it.

**Live:** https://neural-playground-self.vercel.app

**Status:** V1 is complete and released. All 8 modules and all 24 experiences are available.

## Curriculum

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
- Runtime dependencies: only `next`, `react` and `react-dom`. No backend or database; everything runs in the browser.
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

- [`docs/project-report.md`](docs/project-report.md): product, architecture, quality status and the V1.1 backlog.
- [`docs/module-experience-standard.md`](docs/module-experience-standard.md): what a complete module contains.
- [`docs/visual-gap-audit.md`](docs/visual-gap-audit.md): visual audit of all eight modules.
- [`docs/image-asset-requests.md`](docs/image-asset-requests.md): pending raster artwork requests.
- [`docs/v1-stabilization-report.md`](docs/v1-stabilization-report.md): inference sampling fixes after the V1 release.
