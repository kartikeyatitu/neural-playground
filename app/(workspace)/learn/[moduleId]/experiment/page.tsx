import type { Metadata } from "next";
import { ExperiencePage, experienceMetadata } from "@/components/learn/module-route/ModulePages";
import { resolveModule } from "../resolve-module";

export async function generateMetadata({ params }: PageProps<"/learn/[moduleId]/experiment">): Promise<Metadata> {
  return experienceMetadata(resolveModule((await params).moduleId), "experiment");
}

/** Allowed to block on `params`: see the note in ../layout.tsx. */
export const instant = false;

/**
 * /learn/<id>/experiment for modules without their own route folder. These modules have no
 * Experiment component yet, so this shows "coming soon". A module gets a component by moving to a
 * dedicated route folder (components/learn/module-route/dedicated-routes.ts).
 */
export default async function ModuleExperimentPage({ params }: PageProps<"/learn/[moduleId]/experiment">) {
  return <ExperiencePage learningModule={resolveModule((await params).moduleId)} experience="experiment" />;
}
