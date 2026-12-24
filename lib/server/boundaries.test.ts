import { readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { GENERATE_MAX_DURATION_SECONDS } from "./config/env";

/** Every source file under `dir`, recursively (tests excluded). */
function sources(dir: string): { file: string; text: string }[] {
  return readdirSync(dir).flatMap((name) => {
    const path = join(dir, name);
    if (statSync(path).isDirectory()) return sources(path);
    return /\.tsx?$/.test(name) && !name.endsWith(".test.ts") ? [{ file: path, text: readFileSync(path, "utf8") }] : [];
  });
}

const server = sources("lib/server");
const app = sources("app");
const clientSide = [...sources("components"), ...sources("lib/studio"), ...sources("lib/llm"), ...app.filter((s) => !s.file.startsWith("app/api"))];

// #region tests-server-boundaries
describe("server-only boundaries", () => {
  it("marks every lib/server module server-only, so a client import fails the build", () => {
    expect(server.filter((s) => !s.text.startsWith('import "server-only";')).map((s) => s.file)).toEqual([]);
  });

  it("reads environment variables (other than the build-time NODE_ENV) only in lib/server/config/env.ts", () => {
    const readers = [...server, ...app, ...clientSide].filter((s) => /process\.env(?!\.NODE_ENV\b)/.test(s.text)).map((s) => s.file);
    expect(readers).toEqual(["lib/server/config/env.ts"]);
  });

  it("never imports lib/server from client-side code or pages", () => {
    expect(clientSide.filter((s) => /lib\/server|\.\.\/server\//.test(s.text)).map((s) => s.file)).toEqual([]);
  });

  it("never wires the test provider into a route or the production dependencies", () => {
    const wired = [...app, ...server.filter((s) => !s.file.endsWith("test-provider.ts"))].filter((s) => /test-provider/.test(s.text)).map((s) => s.file);
    expect(wired).toEqual([]);
    // Production resolves the provider from configuration only (see runtime.test.ts).
    expect(readFileSync("lib/server/runtime.ts", "utf8")).toMatch(/provider: resolveProvider,/);
  });

  it("exposes no NEXT_PUBLIC_ variable, and imports a provider SDK only in lib/server/llm/providers", () => {
    const all = [...server, ...app, ...clientSide];
    expect(all.filter((s) => /NEXT_PUBLIC_/.test(s.text)).map((s) => s.file)).toEqual([]);
    const sdkImporters = all.filter((s) => /from "(@anthropic-ai|openai|@google\/genai)/.test(s.text)).map((s) => s.file);
    expect(sdkImporters.filter((file) => !file.startsWith("lib/server/llm/providers/"))).toEqual([]);
  });

  it("keeps the generate route's platform limit equal to the one the request deadline is bounded by", () => {
    expect(readFileSync("app/api/llm/generate/route.ts", "utf8")).toContain(`export const maxDuration = ${GENERATE_MAX_DURATION_SECONDS};`);
  });

  it("keeps the API routes thin: they only wire handlers", () => {
    for (const s of app.filter((x) => x.file.startsWith("app/api"))) expect(s.text.split("\n").length, s.file).toBeLessThan(30);
  });
});
// #endregion
