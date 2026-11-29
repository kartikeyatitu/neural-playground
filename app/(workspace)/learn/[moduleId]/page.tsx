import type { Metadata } from "next";
import { ModulePreview } from "@/components/learn/ModulePreview";
import { LessonView } from "@/components/learn/lesson/LessonView";
import { getLesson } from "@/content/lessons";
import { resolveModule } from "./resolve-module";

export async function generateMetadata({ params }: PageProps<"/learn/[moduleId]">): Promise<Metadata> {
  const { title, summary } = resolveModule((await params).moduleId);
  return { title, description: summary };
}

/**
 * /learn/<id>: the Learn experience.
 * Modules with a written lesson get the full lesson; the rest get their introduction
 * and objectives until their lesson ships.
 */
export default async function ModuleLearnPage({ params }: PageProps<"/learn/[moduleId]">) {
  const learningModule = resolveModule((await params).moduleId);
  const lesson = getLesson(learningModule.id);

  return lesson ? (
    <LessonView learningModule={learningModule} lesson={lesson} />
  ) : (
    <ModulePreview learningModule={learningModule} />
  );
}
