/**
 * Curriculum workspaces: shared tools such as the Prompt Studio that a curriculum group links to but
 * that are not modules (unnumbered, no Learn / Experiment / Implement pages). Kept in its own small
 * module with no imports, because the client-side header reads it on every page.
 */
export interface CurriculumWorkspace {
  title: string;
  href: string;
  /** One line for the Learning Hub. */
  summary: string;
}

export const PROMPT_STUDIO_WORKSPACE: CurriculumWorkspace = {
  title: "Prompt Studio",
  href: "/playground/prompt-studio",
  summary: "Build a provider-neutral model request, check it against the model's capabilities and inspect it.",
};

/** Every workspace, for lookups that do not need the full curriculum registry. */
export const CURRICULUM_WORKSPACES: readonly CurriculumWorkspace[] = [PROMPT_STUDIO_WORKSPACE];

/** The workspace at or above `pathname`, or undefined. */
export function findWorkspace(pathname: string): CurriculumWorkspace | undefined {
  return CURRICULUM_WORKSPACES.find((w) => pathname === w.href || pathname.startsWith(`${w.href}/`));
}
