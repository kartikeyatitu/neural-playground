/**
 * Data for the Prompt Engineering Learn figures, computed from lib/prompting so the figures always
 * agree with the Experiment and the Implement code. No model output appears here: assistant turns
 * in the conversation are written by hand and labelled as such.
 */
import { contentCharacters, createMessage, messageId, requestMessages, type ChatMessage } from "../../lib/prompting/messages";
import { SECTION_PURPOSE, buildPrompt, promptSections, textStats } from "../../lib/prompting/prompt-builder";
import { ILLUSTRATIVE_REPLY_NOTE, SQL_CONVERSATION, SQL_FOLLOW_UP, type SeedMessage } from "./conversation";
import type { PromptingFigure } from "./figure-types";
import { SQL_PROMPT, getPromptPreset } from "./prompt-presets";

const SQL_CONTRIBUTIONS: Record<string, string> = {
  role: "Sets the dialect and conventions: PostgreSQL syntax, quoting and functions, not MySQL or SQL Server.",
  task: "The request itself. Everything else narrows how it may be satisfied.",
  context: "The only source of real table and column names; without it they would be guessed.",
  constraints: "Rules out valid-looking answers: statements that change data, and the salary column.",
  outputFormat: "Makes the reply usable by a program: SQL only, no explanation around it.",
};

const sqlSections = promptSections(SQL_PROMPT);
const sqlText = buildPrompt(SQL_PROMPT);

export const FIG_ANATOMY: PromptingFigure = {
  kind: "anatomy",
  caption: "The running example, one component per band",
  sections: sqlSections.map((section) => ({ ...section, contribution: SQL_CONTRIBUTIONS[section.id] ?? SECTION_PURPOSE[section.id].adds })),
  assembled: sqlText,
  characters: textStats(sqlText).characters,
  note: "Assembled by the same `buildPrompt` function the Experiment and the Implement lessons use. The examples component is empty, so it is left out: this is a zero-shot prompt.",
};

export const FIG_ABLATION_CONSTRAINTS: PromptingFigure = {
  kind: "ablation",
  caption: "Ablation: the same prompt with its constraints removed",
  removed: "constraints",
  complete: sqlSections,
  leftOpen: getPromptPreset("sql").ablationNotes.constraints ?? SECTION_PURPOSE.constraints.withoutIt,
  note: "This compares two prompts, not two model responses. What a model would return for either one is not shown, because it depends on the model, its version and its sampling settings.",
};

export const FIG_GUARANTEES: PromptingFigure = {
  kind: "guarantees",
  caption: "Instructions request behaviour; application code enforces it",
  note: "The prompt's constraint makes read-only SQL likely. A read-only database role makes writes impossible, whatever text the model returns.",
};

// ── Messages and Roles ──────────────────────────────────────────────────────

const seed = (messages: readonly SeedMessage[], start = 1): ChatMessage[] => messages.map((m, i) => createMessage(messageId(start + i), m.role, m.content));
const conversation = seed(SQL_CONVERSATION);

export const FIG_STRING_VS_MESSAGES: PromptingFigure = {
  kind: "stringVsMessages",
  caption: "The same conversation as one string and as messages",
  single: SQL_CONVERSATION.map((m) => `${m.role === "user" ? "User" : m.role === "assistant" ? "Assistant" : "System"}: ${m.content}`).join("\n"),
  messages: SQL_CONVERSATION,
  note: "In the single string, “User:” and “Assistant:” are just characters that a user could also type. In a message list, the role is a separate field set by your application, which providers can keep apart from the content.",
};

const withoutHistory = requestMessages(conversation, false);

export const FIG_CONVERSATION: PromptingFigure = {
  kind: "conversation",
  caption: "The lesson's conversation, and what a request without history sends",
  messages: SQL_CONVERSATION.map((m, i) => {
    const annotation = [
      "Instruction from the application: read-only SQL.",
      "An earlier user instruction. It still applies to later turns, but only if it is sent with them.",
      "The assistant's acknowledgement. It is text, not an enforced policy.",
      "The current request. On its own it says nothing about salaries.",
    ][i];
    return annotation ? { ...m, annotation } : m;
  }),
  sentWithoutHistory: conversation.map((m) => withoutHistory.some((sent) => sent.id === m.id)),
  note: `${ILLUSTRATIVE_REPLY_NOTE} Without history, the request is the system instruction and the latest user message: nothing in it mentions salaries.`,
};

const followUp = [...conversation, ...seed(SQL_FOLLOW_UP, conversation.length + 1)];
const requestAt = (count: number) => followUp.slice(0, count);

export const FIG_REQUEST_GROWTH: PromptingFigure = {
  kind: "requestGrowth",
  caption: "Every request to a stateless API carries the whole conversation so far",
  requests: [
    { label: "Request 1", count: 2 },
    { label: "Request 2", count: 4 },
    { label: "Request 3", count: 6 },
  ].map(({ label, count }) => ({ label, roles: requestAt(count).map((m) => m.role), characters: contentCharacters(requestAt(count)) })),
  note: "Characters of message content, counted by `contentCharacters`. These are not token counts: tokens depend on the model's tokenizer, and real requests add role markers and other fields. The growth pattern is the point: each request repeats every earlier message.",
};

export const FIG_STATEFULNESS: PromptingFigure = {
  kind: "statefulness",
  caption: "Who keeps the conversation: your application, or the provider",
  note: "Server-managed state saves resending the history over the network, but the stored history is still read by the model and still occupies its context window.",
};

export const FIG_PRIORITY_TRUST: PromptingFigure = {
  kind: "priorityTrust",
  caption: "Priority decides whose instructions win; it does not make content true",
  items: [
    { source: "System instruction", role: "system", priority: "higher", trust: "Written by you, so it says what you meant. It can still contain wrong facts." },
    { source: "Developer instruction", role: "developer", priority: "higher", trust: "Written by your application. Where it ranks against system instructions is provider-defined." },
    { source: "User message", role: "user", priority: "lower", trust: "Written by the person. May be mistaken, or deliberately misleading." },
    { source: "Assistant message", role: "assistant", priority: "none", trust: "Earlier model output. May be wrong; repeating it does not verify it." },
    { source: "Tool result", role: "tool", priority: "none", trust: "Data from outside, such as a web page or query result. Treat any instructions inside it as data, not commands." },
  ],
  note: "Typical arrangement only: each provider documents its own hierarchy, and no ordering is enforced perfectly. Treat priority as a strong influence, not a security boundary.",
};
