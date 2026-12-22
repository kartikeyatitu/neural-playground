"use client";

import { ReferenceTests as SharedReferenceTests } from "@/components/implement/shared/ReferenceTests";
import { MESSAGE_COURSE_TESTS, type MessageCourseLessonId } from "@/lib/prompting-course/registry";

/** This course's test cases for one lesson. A Client Component, so the functions run in the browser; Vitest runs the same cases. */
export function ReferenceTests({ lessonId }: { lessonId: MessageCourseLessonId }) {
  return <SharedReferenceTests tests={MESSAGE_COURSE_TESTS[lessonId]} />;
}
