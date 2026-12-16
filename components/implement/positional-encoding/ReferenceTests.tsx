"use client";

import { ReferenceTests as SharedReferenceTests } from "@/components/implement/shared/ReferenceTests";
import { COURSE_TESTS, type CourseLessonId } from "@/lib/positional-course/registry";

/** The Positional Encoding course's test cases for one lesson; Vitest runs the same cases. */
export function ReferenceTests({ lessonId }: { lessonId: CourseLessonId }) {
  return <SharedReferenceTests tests={COURSE_TESTS[lessonId]} />;
}
