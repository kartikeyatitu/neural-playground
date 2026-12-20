"use client";

import { CandidateExercise as SharedCandidateExercise, type CandidateSource } from "@/components/implement/shared/CandidateExercise";
import { LessonRunner as SharedLessonRunner } from "@/components/implement/shared/LessonRunner";
import { ReferenceTests as SharedReferenceTests } from "@/components/implement/shared/ReferenceTests";
import { TB_COURSE_TESTS, TB_EXERCISES, TB_RUNNERS, type TbCourseLessonId } from "@/lib/transformer-course/registry";

/** Client islands bound to the Transformer Blocks registry (functions cannot be passed from the server). */
export function TbExercise({ lessonId, sources }: { lessonId: TbCourseLessonId; sources: readonly CandidateSource[] }) {
  return <SharedCandidateExercise lessonId={lessonId} exercise={TB_EXERCISES[lessonId]} sources={sources} />;
}
export function TbRunner({ lessonId }: { lessonId: TbCourseLessonId }) {
  return <SharedLessonRunner runner={TB_RUNNERS[lessonId]} />;
}
export function TbTests({ lessonId }: { lessonId: TbCourseLessonId }) {
  return <SharedReferenceTests tests={TB_COURSE_TESTS[lessonId]} />;
}
