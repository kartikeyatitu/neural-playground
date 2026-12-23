/**
 * Role prompting ("You are a security engineer…") and how it differs from API message roles.
 * A persona is text inside the prompt; a message role is a field of the request that says who sent
 * the text. The same persona can be placed in a system message or a user message.
 */
import { createMessage, type ChatMessage } from "./messages";
import { buildPrompt, normalizeContent } from "./prompt-builder";

// #region persona-types
export interface Persona {
  readonly id: string;
  readonly label: string;
  /** The persona instruction, e.g. "You are a database engineer who…". */
  readonly instruction: string;
}
// #endregion

// #region compose-role-prompt
/** The same task under one persona: the persona fills the ROLE section, everything else is shared. */
export function composeRolePrompt(persona: Persona, task: string, context: string, outputFormat: string): string {
  return buildPrompt({ role: persona.instruction, task, context, outputFormat });
}

/** One prompt per persona for the same task, for side-by-side comparison. Only the ROLE section differs. */
export function compareUnderPersonas(personas: readonly Persona[], task: string, context: string, outputFormat: string): { persona: Persona; prompt: string }[] {
  return personas.map((persona) => ({ persona, prompt: composeRolePrompt(persona, task, context, outputFormat) }));
}

/**
 * Where the persona text goes in a request. As a system instruction it is application-level
 * framing; inside the user message it is just part of what the user asked. The words are the same;
 * the message role (who said it) is different.
 */
export function personaPlacements(persona: Persona, task: string): { asSystem: ChatMessage[]; inUserMessage: ChatMessage[] } {
  const instruction = normalizeContent(persona.instruction);
  const request = normalizeContent(task);
  return {
    asSystem: [createMessage("p1", "system", instruction), createMessage("p2", "user", request)],
    inUserMessage: [createMessage("p1", "user", [instruction, request].filter((t) => t !== "").join("\n\n"))],
  };
}
// #endregion
