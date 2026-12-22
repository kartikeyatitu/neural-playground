"use client";

import { ReferenceTests as SharedReferenceTests } from "@/components/implement/shared/ReferenceTests";
import { PROMPT_COURSE_TESTS, type PromptCourseLessonId } from "@/lib/prompting-course/registry";

/** This course's test cases for one lesson. A Client Component, so the functions run in the browser; Vitest runs the same cases. */
export function ReferenceTests({ lessonId }: { lessonId: PromptCourseLessonId }) {
  return <SharedReferenceTests tests={PROMPT_COURSE_TESTS[lessonId]} />;
}
