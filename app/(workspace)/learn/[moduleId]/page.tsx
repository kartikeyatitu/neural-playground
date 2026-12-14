import type { Metadata } from "next";
import { LearnPage, learnMetadata } from "@/components/learn/module-route/ModulePages";
import { resolveModule } from "./resolve-module";

export async function generateMetadata({ params }: PageProps<"/learn/[moduleId]">): Promise<Metadata> {
  return learnMetadata(resolveModule((await params).moduleId));
}

/** Allowed to block on `params`: see the note in ./layout.tsx. */
export const instant = false;

/** /learn/<id> for modules without their own route folder. */
export default async function ModuleLearnPage({ params }: PageProps<"/learn/[moduleId]">) {
  return <LearnPage learningModule={resolveModule((await params).moduleId)} />;
}
