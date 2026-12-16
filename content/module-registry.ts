/**
 * Lookup, validation and navigation helpers for learning modules.
 * Pure functions over content/modules.ts: no React or Next.js imports, so they are
 * unit-tested directly and usable from Server Components, Client Components and tests.
 */
import { MODULE_IDS, learningModules, type LearningModule, type ModuleId } from "./modules";

const MODULE_DETAILS_BY_ID = Object.fromEntries(learningModules.map((module) => [module.id, module])) as Record<
  ModuleId,
  LearningModule
>;

/** The three experiences every module offers. Lesson sections live in content/lessons. */
export type ModuleExperienceId = "learn" | "experiment" | "implement";

export interface ModuleExperience {
  id: ModuleExperienceId;
  label: string;
  /** URL segment below /learn/<id>; null for Learn, which lives at /learn/<id> itself. */
  segment: string | null;
  /** What this experience is for, the same for every module. */
  purpose: string;
  /** Shown where the experience is not built yet for a module. */
  upcoming: string;
}

/** Experiences in tab order. The single place that describes what each one offers. */
export const MODULE_EXPERIENCES: readonly ModuleExperience[] = [
  {
    id: "learn",
    label: "Learn",
    segment: null,
    purpose: "Understand the concepts, with diagrams and worked examples.",
    upcoming: "The full lesson, with diagrams and worked examples,",
  },
  {
    id: "experiment",
    label: "Experiment",
    segment: "experiment",
    purpose: "Explore the algorithms interactively: change the input and watch each step.",
    upcoming: "An interactive playground, where you change inputs and watch each step of the algorithm,",
  },
  {
    id: "implement",
    label: "Implement",
    segment: "implement",
    purpose: "Build the algorithms yourself in TypeScript, with runnable examples and tests.",
    upcoming: "Step-by-step TypeScript implementations, with tests and exercises,",
  },
];

export function getExperience(id: ModuleExperienceId): ModuleExperience {
  const experience = MODULE_EXPERIENCES.find((item) => item.id === id);
  if (!experience) throw new Error(`Unknown experience: ${id}`);
  return experience;
}

/**
 * - "available": built and working.
 * - "overview": Learn only; the module's introduction and objectives, without the full lesson.
 * - "upcoming": not built yet; the route says so.
 */
export type ExperienceStatus = "available" | "overview" | "upcoming";

/** Reads content/modules.ts, the single source of truth for what each module offers. */
export function getExperienceStatus(moduleId: ModuleId, experience: ModuleExperienceId): ExperienceStatus {
  const { availability } = MODULE_DETAILS_BY_ID[moduleId];
  switch (experience) {
    case "learn":
      return availability.learn === "lesson" ? "available" : "overview";
    case "experiment":
      return availability.experiment ? "available" : "upcoming";
    case "implement":
      return availability.implement ? "available" : "upcoming";
  }
}

/** The modules a learner should complete before `id`, in path order. */
export function getPrerequisites(id: ModuleId): LearningModule[] {
  return MODULE_DETAILS_BY_ID[id].prerequisites.flatMap((prerequisite) => {
    const found = learningModules.find((module) => module.id === prerequisite);
    return found ? [found] : [];
  });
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

/** The module for a known ID. Every ModuleId has a module, so this never fails at runtime. */
export function requireModule(id: ModuleId): LearningModule {
  const learningModule = getModule(id);
  if (!learningModule) throw new Error(`No module with ID "${id}"`);
  return learningModule;
}

/** URL of a module experience. */
export function moduleHref(id: ModuleId, experience: ModuleExperienceId = "learn"): string {
  const segment = MODULE_EXPERIENCES.find((e) => e.id === experience)?.segment;
  return segment ? `/learn/${id}/${segment}` : `/learn/${id}`;
}

/**
 * Whether an in-app link leads somewhere usable: /learn/<module>[/<experience>][#hash] links
 * are available only when that experience is (so lessons never send learners to a
 * "coming soon" page); any other link is left alone.
 */
export function isHrefAvailable(href: string): boolean {
  const match = /^\/learn\/([^/#?]+)(?:\/([^/#?]+))?\/?(?:[#?].*)?$/.exec(href);
  if (!match) return true;
  const [, id = "", segment] = match;
  if (!isModuleId(id)) return false;
  const experience = segment === undefined ? MODULE_EXPERIENCES[0] : MODULE_EXPERIENCES.find((e) => e.segment === segment);
  if (!experience) return false;
  return experience.id === "learn" || getExperienceStatus(id, experience.id) === "available";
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
