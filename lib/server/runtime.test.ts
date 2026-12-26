import { createHash, randomBytes } from "node:crypto";
import { afterEach, describe, expect, it, vi } from "vitest";
import { parseServerConfig, type Env } from "./config/env";
import { resolveProvider } from "./runtime";

const base: Env = { LLM_ENABLED: "true", LLM_SESSION_KEYS: `k1:${randomBytes(32).toString("base64url")}`, LLM_ACCESS_CODES: `alice:${createHash("sha256").update("alice-access-code-123456").digest("hex")}` };
const KEY = "sk-ant-test-0000000000000000000000000000";
function config(env: Env) {
  const r = parseServerConfig({ ...base, ...env });
  if (!r.enabled) throw new Error(`config disabled: ${r.reason}`);
  return r.config;
}

afterEach(() => vi.unstubAllGlobals());

// #region tests-runtime
describe("production provider wiring", () => {
  it("has no provider unless LLM_PROVIDER selects one: an API key alone enables nothing", () => {
    expect(resolveProvider(config({}))).toBeNull();
    expect(resolveProvider(config({ ANTHROPIC_API_KEY: KEY }))).toBeNull();
  });

  it("creates the Anthropic adapter lazily, once per key, without any network request", () => {
    const fetch = vi.fn();
    vi.stubGlobal("fetch", fetch);
    const first = resolveProvider(config({ LLM_PROVIDER: "anthropic", ANTHROPIC_API_KEY: KEY }));
    expect(first?.id).toBe("anthropic");
    expect(resolveProvider(config({ LLM_PROVIDER: "anthropic", ANTHROPIC_API_KEY: KEY }))).toBe(first);
    const rotated = resolveProvider(config({ LLM_PROVIDER: "anthropic", ANTHROPIC_API_KEY: `${KEY}1` }));
    expect(rotated).not.toBe(first);
    expect(fetch).not.toHaveBeenCalled();
  });
});
// #endregion
