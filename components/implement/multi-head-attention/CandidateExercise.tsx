"use client";

import { CandidateExercise as SharedCandidateExercise, type CandidateSource } from "@/components/implement/shared/CandidateExercise";
import { MULTI_HEAD_EXERCISES, type MultiHeadCourseLessonId } from "@/lib/multi-head-course/registry";

/** The Multi-Head Attention course's "find the correct implementation" exercise for one lesson. */
export function CandidateExercise({ lessonId, sources }: { lessonId: MultiHeadCourseLessonId; sources: readonly CandidateSource[] }) {
  return <SharedCandidateExercise lessonId={lessonId} exercise={MULTI_HEAD_EXERCISES[lessonId]} sources={sources} />;
}
