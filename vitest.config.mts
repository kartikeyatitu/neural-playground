import { fileURLToPath } from "node:url";
import { configDefaults, defineConfig } from "vitest/config";

export default defineConfig({
  resolve: {
    alias: {
      // `import "server-only"` marks modules that must never reach a client bundle. Next.js resolves it
      // for server code; in Vitest (plain Node) point it at the same no-op file Next uses on the server.
      "server-only": fileURLToPath(new URL("./node_modules/next/dist/compiled/server-only/empty.js", import.meta.url)),
    },
  },
  test: {
    // Pure TypeScript logic (math, tokenization) runs in Node; no DOM needed.
    environment: "node",
    include: ["**/*.test.ts"],
    // Vitest's defaults only exclude node_modules and .git; skip Next.js build output too.
    exclude: [...configDefaults.exclude, ".next/**"],
  },
});
