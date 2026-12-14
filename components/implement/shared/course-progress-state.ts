/**
 * Which lessons a learner has completed in this visit. Pure, so it is tested without a
 * browser. Deliberately not persisted: the project stores no progress anywhere.
 */
export interface CourseProgress {
  completed: readonly string[];
}

export type ProgressAction = { type: "complete"; lessonId: string } | { type: "reset" };

export const INITIAL_PROGRESS: CourseProgress = { completed: [] };

export function progressReducer(state: CourseProgress, action: ProgressAction): CourseProgress {
  switch (action.type) {
    case "complete":
      if (action.lessonId.trim() === "" || state.completed.includes(action.lessonId)) return state;
      return { completed: [...state.completed, action.lessonId] };
    case "reset":
      return state.completed.length === 0 ? state : INITIAL_PROGRESS;
  }
}

export const isLessonComplete = (state: CourseProgress, lessonId: string) => state.completed.includes(lessonId);
