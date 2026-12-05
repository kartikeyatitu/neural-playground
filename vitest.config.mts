import { configDefaults, defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    // Pure TypeScript logic (math, tokenization) runs in Node; no DOM needed.
    environment: "node",
    include: ["**/*.test.ts"],
    // Vitest's defaults only exclude node_modules and .git; skip Next.js build output too.
    exclude: [...configDefaults.exclude, ".next/**"],
  },
});
