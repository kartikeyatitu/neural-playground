import { createGenerateHandler } from "@/lib/server/llm/execution";
import { productionDeps } from "@/lib/server/runtime";

/**
 * POST /api/llm/generate: non-streaming model execution. Thin on purpose: every guard, the service
 * and the error handling live in lib/server/llm/execution.ts. Only POST is exported, so Next.js
 * answers other methods with 405. POST handlers are never cached; responses also set
 * Cache-Control: no-store. No `runtime` export: Cache Components requires the default Node.js runtime.
 */
export const maxDuration = 60;

const handle = createGenerateHandler(productionDeps);

export async function POST(request: Request): Promise<Response> {
  return handle(request);
}
