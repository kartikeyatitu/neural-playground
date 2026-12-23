import { MODULE_IDS, type ModuleId } from "../../../content/modules";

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
export const DEDICATED_ROUTE_MODULES = ["tokenization", "embeddings", "positional-encoding", "self-attention", "multi-head-attention", "transformer-blocks", "transformer-architectures", "llm-inference", "prompt-fundamentals", "messages-and-roles", "prompting-techniques"] as const satisfies readonly ModuleId[];

export function hasDedicatedRoute(id: ModuleId): boolean {
  return (DEDICATED_ROUTE_MODULES as readonly ModuleId[]).includes(id);
}

/** A route parameter that is never a module ID: resolveModule() turns it into the 404 page. */
export const NO_MODULE_PLACEHOLDER = "__no-module__";

/**
 * The IDs the generic app/(workspace)/learn/[moduleId]/ routes prerender: every module without a
 * folder of its own. Cache Components requires at least one entry, so once every module has a
 * folder (V1) a reserved placeholder is returned instead; it prerenders the 404 page, and unknown
 * IDs still reach notFound() at request time.
 */
export function genericRouteModuleIds(): string[] {
  const ids: string[] = MODULE_IDS.filter((id) => !hasDedicatedRoute(id));
  return ids.length > 0 ? ids : [NO_MODULE_PLACEHOLDER];
}
