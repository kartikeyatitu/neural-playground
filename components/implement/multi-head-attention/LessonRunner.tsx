"use client";

import { LessonRunner as SharedLessonRunner } from "@/components/implement/shared/LessonRunner";
import { MULTI_HEAD_RUNNERS, type MultiHeadCourseLessonId } from "@/lib/multi-head-course/registry";

/** The Multi-Head Attention course's runner for one lesson (see lib/multi-head-course/registry.ts). */
export function LessonRunner({ lessonId }: { lessonId: MultiHeadCourseLessonId }) {
  return <SharedLessonRunner runner={MULTI_HEAD_RUNNERS[lessonId]} />;
}
