import "server-only";

/**
 * Production wiring for the model API routes. M3 has no real provider: `provider` is null, so even
 * with LLM_ENABLED=true and complete configuration the API answers "not available" and no provider
 * is ever invoked. M4 replaces null with the Anthropic adapter, after its approval gate.
 */
import { randomUUID } from "node:crypto";
import { readServerConfig } from "./config/env";
import { createLimiterStore } from "./limiter-store";
import type { ExecutionDeps } from "./llm/execution";

// #region production-deps
/** One store per server instance (module scope), shared by every request this instance handles. */
const store = createLimiterStore();

export const productionDeps: ExecutionDeps = {
  config: readServerConfig,
  provider: null,
  store,
  now: () => Date.now(),
  monotonic: () => performance.now(),
  requestId: () => randomUUID(),
  // One metadata line per request; no prompt, response, code or token is ever logged.
  log: (entry) => console.info(JSON.stringify({ event: "llm-api", ...entry })),
};
// #endregion
