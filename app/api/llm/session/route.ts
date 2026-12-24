import { createSessionHandlers } from "@/lib/server/auth/handlers";
import { productionDeps } from "@/lib/server/runtime";

/**
 * /api/llm/session: GET status, POST sign in with an access code, DELETE sign out. The GET handler
 * reads the request's cookies, so it runs per request and is never prerendered or cached.
 */
const handlers = createSessionHandlers(productionDeps);

export async function GET(request: Request): Promise<Response> {
  return handlers.GET(request);
}

export async function POST(request: Request): Promise<Response> {
  return handlers.POST(request);
}

export async function DELETE(request: Request): Promise<Response> {
  return handlers.DELETE(request);
}
