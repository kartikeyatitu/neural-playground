"use client";

import { LessonRunner as SharedLessonRunner } from "@/components/implement/shared/LessonRunner";
import { RUNNERS, type CourseLessonId } from "@/lib/attention-course/registry";

/** The Self-Attention course's runner for one lesson (see lib/attention-course/registry.ts). */
export function LessonRunner({ lessonId }: { lessonId: CourseLessonId }) {
  return <SharedLessonRunner runner={RUNNERS[lessonId]} />;
}
