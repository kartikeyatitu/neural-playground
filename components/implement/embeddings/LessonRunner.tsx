"use client";

import { LessonRunner as SharedLessonRunner } from "@/components/implement/shared/LessonRunner";
import { RUNNERS, type ExerciseLessonId } from "@/lib/embeddings-course/registry";

/** The Embeddings course's runner for one lesson (see lib/embeddings-course/registry.ts). */
export function LessonRunner({ lessonId }: { lessonId: ExerciseLessonId }) {
  return <SharedLessonRunner runner={RUNNERS[lessonId]} />;
}
