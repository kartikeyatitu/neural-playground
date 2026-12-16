"use client";

import { CandidateExercise as SharedCandidateExercise, type CandidateSource } from "@/components/implement/shared/CandidateExercise";
import { EXERCISES, type ExerciseLessonId } from "@/lib/embeddings-course/registry";

/** The Embeddings course's "find the correct implementation" exercise for one lesson. */
export function CandidateExercise({ lessonId, sources }: { lessonId: ExerciseLessonId; sources: readonly CandidateSource[] }) {
  return <SharedCandidateExercise lessonId={lessonId} exercise={EXERCISES[lessonId]} sources={sources} />;
}
