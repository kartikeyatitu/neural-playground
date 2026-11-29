/**
 * Lookup, validation and navigation helpers for learning modules.
 * Pure functions over content/modules.ts: no React or Next.js imports, so they are
 * unit-tested directly and usable from Server Components, Client Components and tests.
 */
import { MODULE_IDS, learningModules, type LearningModule, type ModuleId } from "./modules";

/** The three experiences every module offers. Lesson sections live in content/lessons. */
export type ModuleExperienceId = "learn" | "experiment" | "implement";

export interface ModuleExperience {
  id: ModuleExperienceId;
  label: string;
  /** URL segment below /learn/<id>; null for Learn, which lives at /learn/<id> itself. */
  segment: string | null;
  /** "upcoming" experiences have a route that says so, but no functionality yet. */
  status: "available" | "upcoming";
}

/** Experiences in tab order. */
export const MODULE_EXPERIENCES: readonly ModuleExperience[] = [
  { id: "learn", label: "Learn", segment: null, status: "available" },
  { id: "experiment", label: "Experiment", segment: "experiment", status: "upcoming" },
  { id: "implement", label: "Implement", segment: "implement", status: "upcoming" },
];

/**
 * Type guard: narrows an untrusted string (e.g. a URL param) to a ModuleId.
 * Exact array membership, so inherited object keys like "__proto__" can never match.
 */
export function isModuleId(value: string): value is ModuleId {
  return (MODULE_IDS as readonly string[]).includes(value);
}

/** The module for an untrusted ID, or undefined if no such module exists. */
export function getModule(id: string): LearningModule | undefined {
  return isModuleId(id) ? learningModules.find((module) => module.id === id) : undefined;
}

/** URL of a module experience. */
export function moduleHref(id: ModuleId, experience: ModuleExperienceId = "learn"): string {
  const segment = MODULE_EXPERIENCES.find((e) => e.id === experience)?.segment;
  return segment ? `/learn/${id}/${segment}` : `/learn/${id}`;
}

export interface AdjacentModules {
  previous: LearningModule | undefined;
  next: LearningModule | undefined;
}

/** Neighbours in the learning path; undefined at either end. */
export function getAdjacentModules(id: ModuleId): AdjacentModules {
  const index = learningModules.findIndex((module) => module.id === id);
  return {
    previous: index > 0 ? learningModules[index - 1] : undefined,
    next: index >= 0 ? learningModules[index + 1] : undefined,
  };
}
