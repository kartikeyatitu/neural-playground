"use client";

import { LessonRunner as SharedLessonRunner } from "@/components/implement/shared/LessonRunner";
import { ReferenceTests as SharedReferenceTests } from "@/components/implement/shared/ReferenceTests";
import { TECHNIQUE_COURSE_TESTS, TECHNIQUE_RUNNERS, type TechniqueCourseLessonId } from "@/lib/prompting-course/techniques-registry";

/** This course's test cases for one lesson, run in the browser; Vitest runs the same cases. */
export function ReferenceTests({ lessonId }: { lessonId: TechniqueCourseLessonId }) {
  return <SharedReferenceTests tests={TECHNIQUE_COURSE_TESTS[lessonId]} />;
}

/** The lesson's compiled code on the learner's own input, for lessons that have a runner. */
export function LessonRunner({ lessonId }: { lessonId: TechniqueCourseLessonId }) {
  const runner = TECHNIQUE_RUNNERS[lessonId];
  return runner ? <SharedLessonRunner runner={runner} /> : null;
}
