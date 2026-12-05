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
}

/** Experiences in tab order. */
export const MODULE_EXPERIENCES: readonly ModuleExperience[] = [
  { id: "learn", label: "Learn", segment: null },
  { id: "experiment", label: "Experiment", segment: "experiment" },
  { id: "implement", label: "Implement", segment: "implement" },
];

/**
 * - "available": fully working.
 * - "preview": the interface exists but shows labelled illustrative data, not real computation.
 * - "upcoming": the route only says the experience is coming.
 */
export type ExperienceStatus = "available" | "preview" | "upcoming";

/** Modules whose Experiment has a UI preview. Must match the experiment page's switch. */
const EXPERIMENT_PREVIEWS: readonly ModuleId[] = ["tokenization"];

export function getExperienceStatus(moduleId: ModuleId, experience: ModuleExperienceId): ExperienceStatus {
  switch (experience) {
    case "learn":
      return "available";
    case "experiment":
      return EXPERIMENT_PREVIEWS.includes(moduleId) ? "preview" : "upcoming";
    case "implement":
      return "upcoming";
  }
}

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
