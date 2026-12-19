"use client";

import { CandidateExercise as SharedCandidateExercise, type CandidateSource } from "@/components/implement/shared/CandidateExercise";
import { EXERCISES, type CourseLessonId } from "@/lib/attention-course/registry";

/** The Self-Attention course's "find the correct implementation" exercise for one lesson. */
export function CandidateExercise({ lessonId, sources }: { lessonId: CourseLessonId; sources: readonly CandidateSource[] }) {
  return <SharedCandidateExercise lessonId={lessonId} exercise={EXERCISES[lessonId]} sources={sources} />;
}
