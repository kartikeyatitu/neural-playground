"use client";

import { ReferenceTests as SharedReferenceTests } from "@/components/implement/shared/ReferenceTests";
import { MULTI_HEAD_COURSE_TESTS, type MultiHeadCourseLessonId } from "@/lib/multi-head-course/registry";

/** The Multi-Head Attention course's test cases for one lesson; Vitest runs the same cases. */
export function ReferenceTests({ lessonId }: { lessonId: MultiHeadCourseLessonId }) {
  return <SharedReferenceTests tests={MULTI_HEAD_COURSE_TESTS[lessonId]} />;
}
