import { notFound } from "next/navigation";
import { getModule } from "@/content/module-registry";
import type { LearningModule } from "@/content/modules";

/**
 * Validates the [moduleId] route param against the registry.
 * Unknown IDs throw notFound(), rendering app/(workspace)/learn/not-found.tsx.
 * Shared by the module layout, its pages and their generateMetadata functions.
 */
export function resolveModule(moduleId: string): LearningModule {
  const learningModule = getModule(moduleId);
  if (!learningModule) notFound();
  return learningModule;
}
