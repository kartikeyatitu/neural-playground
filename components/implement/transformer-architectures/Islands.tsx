"use client";

import { CandidateExercise as SharedCandidateExercise, type CandidateSource } from "@/components/implement/shared/CandidateExercise";
import { LessonRunner as SharedLessonRunner } from "@/components/implement/shared/LessonRunner";
import { ReferenceTests as SharedReferenceTests } from "@/components/implement/shared/ReferenceTests";
import { TA_COURSE_TESTS, TA_EXERCISES, TA_RUNNERS, type TaCourseLessonId } from "@/lib/architectures-course/registry";

/** Client islands bound to the Transformer Architectures registry (functions cannot be passed from the server). */
export function TaExercise({ lessonId, sources }: { lessonId: TaCourseLessonId; sources: readonly CandidateSource[] }) {
  return <SharedCandidateExercise lessonId={lessonId} exercise={TA_EXERCISES[lessonId]} sources={sources} />;
}
export function TaRunner({ lessonId }: { lessonId: TaCourseLessonId }) {
  return <SharedLessonRunner runner={TA_RUNNERS[lessonId]} />;
}
export function TaTests({ lessonId }: { lessonId: TaCourseLessonId }) {
  return <SharedReferenceTests tests={TA_COURSE_TESTS[lessonId]} />;
}
