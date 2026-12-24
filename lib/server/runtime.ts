import "server-only";

/**
 * Production wiring for the model API routes. The provider comes from configuration on each
 * request: with no LLM_PROVIDER (the deployed default) it is null and the API answers "not
 * available"; with LLM_PROVIDER=anthropic and a key, the Anthropic adapter is created on first use.
 * Nothing here runs at import or build time, so pages build without any credential.
 */
import { randomUUID } from "node:crypto";
import { readServerConfig, type ServerConfig } from "./config/env";
import { createLimiterStore } from "./limiter-store";
import type { ExecutionDeps } from "./llm/execution";
import type { LlmProvider } from "./llm/provider";
import { createAnthropicMessagesApi, createAnthropicProvider } from "./llm/providers/anthropic";

// #region production-deps
/** One store per server instance (module scope), shared by every request this instance handles. */
const store = createLimiterStore();

/** One SDK client per instance and key; a rotated key gets a new client on the next request. */
let anthropic: { readonly key: string; readonly provider: LlmProvider } | null = null;

export function resolveProvider(config: ServerConfig): LlmProvider | null {
  const selected = config.provider;
  if (selected === null) return null;
  if (anthropic?.key !== selected.apiKey) anthropic = { key: selected.apiKey, provider: createAnthropicProvider(createAnthropicMessagesApi(selected.apiKey)) };
  return anthropic.provider;
}

export const productionDeps: ExecutionDeps = {
  config: readServerConfig,
  provider: resolveProvider,
  store,
  now: () => Date.now(),
  monotonic: () => performance.now(),
  requestId: () => randomUUID(),
  // One metadata line per request: ids, model, outcome, duration and reported token counts. Never
  // prompts, responses, access codes, session tokens or keys.
  log: (entry) => console.info(JSON.stringify({ event: "llm-api", ...entry })),
};
// #endregion
