import type { ModuleId } from "@/content/modules";

/**
 * Modules served from their own route folder, app/(workspace)/learn/<id>/, instead of the generic
 * app/(workspace)/learn/[moduleId]/ routes.
 *
 * Why: a route's client bundle contains every Client Component its pages can render. If one
 * [moduleId]/experiment page rendered every module's lab, each module would download every other
 * module's lab code. A folder per module gives each its own bundle. These pages also never read
 * `params`, so they stay fully static and navigations into them are instant.
 *
 * A module needs an entry here (and a folder) as soon as it has an Experiment or Implement
 * component; dedicated-routes.test.ts checks both.
 */
export const DEDICATED_ROUTE_MODULES = ["tokenization", "embeddings", "positional-encoding", "self-attention", "multi-head-attention"] as const satisfies readonly ModuleId[];

export function hasDedicatedRoute(id: ModuleId): boolean {
  return (DEDICATED_ROUTE_MODULES as readonly ModuleId[]).includes(id);
}
