"use client";

import { CandidateExercise as SharedCandidateExercise, type CandidateSource } from "@/components/implement/shared/CandidateExercise";
import { LessonRunner as SharedLessonRunner } from "@/components/implement/shared/LessonRunner";
import { ReferenceTests as SharedReferenceTests } from "@/components/implement/shared/ReferenceTests";
import { LI_COURSE_TESTS, LI_EXERCISES, LI_RUNNERS, type LiCourseLessonId } from "@/lib/inference-course/registry";

/** Client islands bound to the LLM Inference registry (functions cannot be passed from the server). */
export function LiExercise({ lessonId, sources }: { lessonId: LiCourseLessonId; sources: readonly CandidateSource[] }) {
  return <SharedCandidateExercise lessonId={lessonId} exercise={LI_EXERCISES[lessonId]} sources={sources} />;
}
export function LiRunner({ lessonId }: { lessonId: LiCourseLessonId }) {
  return <SharedLessonRunner runner={LI_RUNNERS[lessonId]} />;
}
export function LiTests({ lessonId }: { lessonId: LiCourseLessonId }) {
  return <SharedReferenceTests tests={LI_COURSE_TESTS[lessonId]} />;
}
