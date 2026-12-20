import { ModuleShell } from "@/components/learn/module-route/ModuleShell";
import { genericRouteModuleIds } from "@/components/learn/module-route/dedicated-routes";
import { resolveModule } from "./resolve-module";

/**
 * Prerender every module that doesn't have its own route folder (dedicated-routes.ts) at build
 * time. Child pages (learn, experiment, implement) receive these params too, so every module
 * route is static. Cache Components requires at least one entry: when every module has its own
 * folder, genericRouteModuleIds() returns a placeholder that renders the 404 page.
 */
export function generateStaticParams(): { moduleId: string }[] {
  return genericRouteModuleIds().map((moduleId) => ({ moduleId }));
}

/**
 * Every module route must be fully static. For an ID that isn't prerendered,
 * Next.js waits for the full render instead of streaming a shell first, so an
 * unknown ID reaches notFound() before any bytes are sent and returns a real 404.
 * (`dynamicParams = false` isn't available when Cache Components is enabled.)
 */
export const ensureStatic = "navigation";

/**
 * These routes read `params`, which Cache Components treats as URL data, so navigations into
 * them may wait for the server. Wrapping the reads in <Suspense> would put a "Loading…" fallback
 * into the prerendered HTML instead of the page, so the segment is allowed to block instead.
 * Modules with real labs don't use these routes: their own folders read no params at all.
 */
export const instant = false;

export default async function ModuleLayout({ children, params }: LayoutProps<"/learn/[moduleId]">) {
  const { moduleId } = await params;
  return <ModuleShell learningModule={resolveModule(moduleId)}>{children}</ModuleShell>;
}
