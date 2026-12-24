/**
 * The Prompt Studio's starting draft: the PostgreSQL example used across Prompt Engineering (and in
 * the approved Figma design). It is a request draft only; there is no response to go with it.
 */
export const STUDIO_EXAMPLE = {
  system: "You are a PostgreSQL expert. Generate read-only SQL using only the supplied schema.",
  user: "Schema: employees(id, name, department, salary)\n\nRetrieve employees in Engineering. Do not include salary.",
  maxOutputTokens: "1024",
} as const;
