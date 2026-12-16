"use client";

import { LessonRunner as SharedLessonRunner } from "@/components/implement/shared/LessonRunner";
import { RUNNERS, type CourseLessonId } from "@/lib/positional-course/registry";

/** The Positional Encoding course's runner for one lesson (see lib/positional-course/registry.ts). */
export function LessonRunner({ lessonId }: { lessonId: CourseLessonId }) {
  return <SharedLessonRunner runner={RUNNERS[lessonId]} />;
}
