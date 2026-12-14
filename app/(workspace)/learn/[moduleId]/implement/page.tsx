import type { Metadata } from "next";
import { ExperiencePage, experienceMetadata } from "@/components/learn/module-route/ModulePages";
import { resolveModule } from "../resolve-module";

export async function generateMetadata({ params }: PageProps<"/learn/[moduleId]/implement">): Promise<Metadata> {
  return experienceMetadata(resolveModule((await params).moduleId), "implement");
}

/** Allowed to block on `params`: see the note in ../layout.tsx. */
export const instant = false;

/**
 * /learn/<id>/implement for modules without their own route folder. These modules have no
 * Implement component yet, so this shows "coming soon". A module gets a component by moving to a
 * dedicated route folder (components/learn/module-route/dedicated-routes.ts).
 */
export default async function ModuleImplementPage({ params }: PageProps<"/learn/[moduleId]/implement">) {
  return <ExperiencePage learningModule={resolveModule((await params).moduleId)} experience="implement" />;
}
