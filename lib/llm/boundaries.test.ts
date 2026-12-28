import { readdirSync, readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";

// Milestone 1 modules are pure: no environment, network, timers, provider SDK or UI imports.
const DIR = "lib/llm";
const sources = readdirSync(DIR)
  .filter((f) => f.endsWith(".ts") && !f.endsWith(".test.ts"))
  .map((f) => ({ file: f, text: readFileSync(`${DIR}/${f}`, "utf8") }));

const FORBIDDEN: readonly (readonly [string, RegExp])[] = [
  ["environment access", /process\.env/],
  ["network access", /\bfetch\s*\(|XMLHttpRequest|WebSocket/],
  ["timers or clock reads", /setTimeout|setInterval|Date\.now|performance\.now|new Date\(/],
  ["a provider SDK", /@anthropic-ai|openai/i],
  ["UI or app imports", /from "(@\/)?(components|app)\//],
  ["Map or Set", /\bnew (Map|Set)\b|\b(Map|Set)</],
  ["eval or Function", /\beval\s*\(|new Function\b/],
  ["any", /:\s*any\b|<any>|as any\b/],
];

describe("lib/llm boundaries", () => {
  it("has exactly the pure model-integration modules (M1, plus the M5 SSE codec)", () => {
    expect(sources.map((s) => s.file).sort()).toEqual(["concurrency.ts", "contract.ts", "models.ts", "policy.ts", "rate-limit.ts", "sse.ts", "validate.ts"]);
  });

  it.each(FORBIDDEN)("contains no %s", (_label, pattern) => {
    expect(sources.filter((s) => pattern.test(s.text)).map((s) => s.file)).toEqual([]);
  });
});
