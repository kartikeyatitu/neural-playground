"use client";

import { createContext, useContext, useReducer, type ReactNode } from "react";
import { INITIAL_PROGRESS, isLessonComplete, progressReducer } from "./course-progress-state";

interface CourseProgressValue {
  isComplete: (lessonId: string) => boolean;
  complete: (lessonId: string) => void;
}

const CourseProgressContext = createContext<CourseProgressValue | null>(null);

/** Session-only lesson completion for one course. Courses without it simply show no ticks. */
export function CourseProgressProvider({ children }: { children: ReactNode }) {
  const [state, dispatch] = useReducer(progressReducer, INITIAL_PROGRESS);
  const value: CourseProgressValue = {
    isComplete: (lessonId) => isLessonComplete(state, lessonId),
    complete: (lessonId) => dispatch({ type: "complete", lessonId }),
  };
  return <CourseProgressContext value={value}>{children}</CourseProgressContext>;
}

/** The course's progress, or null when the page has no CourseProgressProvider. */
export function useCourseProgress(): CourseProgressValue | null {
  return useContext(CourseProgressContext);
}
