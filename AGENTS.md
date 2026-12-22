<!-- BEGIN:nextjs-agent-rules -->

## This is NOT the Next.js you know

This version has breaking changes — APIs, conventions, and file structure may all differ from your training data. Read the relevant guide in `node_modules/next/dist/docs/` (resolved from this file's directory; in monorepos the `next` package may not be visible from the repo root) before writing any code. Heed deprecation notices.

This block is written and re-added by `next dev` — verify at `node_modules/next/dist/server/lib/generate-agent-files.js`. Removing it from a diff only re-creates the uncommitted change; committing it with your work keeps the tree clean.

<!-- END:nextjs-agent-rules -->

## Project conventions

- `content/modules.ts` is the single source of truth for curriculum groups and modules. Planned topics are
  strings in a group's `upcoming` list, never routable `ModuleId`s.
- Pure logic lives in `lib/` with Vitest tests; `lib/` never imports from `components/`. Interaction state
  is a pure reducer with a derived view.
- Code shown on Implement pages comes from `// #region` blocks via `npm run snippets`; never paste code
  into lesson content.
- Do not use `any`, `eval`, `Function`, `Set` or `Map`, and do not add dependencies without approval.
- Never fabricate model responses, token counts, costs, latencies or verification results. No model API is
  called until a milestone explicitly approves it.
