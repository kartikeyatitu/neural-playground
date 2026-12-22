/**
 * Reference tests for the two Prompt Engineering Implement courses, per lesson. Each test calls the
 * real compiled function; "Run tests" in the browser and Vitest (registry.test.ts) run the same
 * cases. Expected values are worked out by hand in each `why`.
 */
import { SQL_CONVERSATION } from "../../content/prompt-engineering/conversation";
import { SQL_PROMPT } from "../../content/prompt-engineering/prompt-presets";
import { deriveMessageView, initialMessageState, messageBuilderReducer } from "../prompting/message-builder-state";
import { deriveView, initialPromptState, promptBuilderReducer } from "../prompting/prompt-builder-state";
import type { CourseTest } from "../course/course-tests";
import {
  changeRole,
  createMessage,
  editContent,
  messageId,
  moveMessage,
  removeMessage,
  requestMessages,
  serializeRequest,
  validateMessages,
  type ChatMessage,
} from "../prompting/messages";
import { PROMPT_SECTION_HEADINGS, PROMPT_SECTION_IDS, ablatePrompt, buildPrompt, normalizeContent, partitionSections, promptSections, renderSection, textStats, validatePrompt } from "../prompting/prompt-builder";

export const PROMPT_COURSE_LESSON_IDS = ["prompt-types", "assembling-prompts", "counting-and-validation", "ablation", "react-builder", "unit-testing"] as const;
export type PromptCourseLessonId = (typeof PROMPT_COURSE_LESSON_IDS)[number];

export const MESSAGE_COURSE_LESSON_IDS = ["message-types", "creating-messages", "immutable-updates", "builder-state", "validation-and-json", "rendering-and-reordering"] as const;
export type MessageCourseLessonId = (typeof MESSAGE_COURSE_LESSON_IDS)[number];

const ids = (messages: readonly ChatMessage[]) => messages.map((m) => m.id);
const conversation = (): ChatMessage[] => SQL_CONVERSATION.map((m, i) => createMessage(messageId(i + 1), m.role, m.content));

export const PROMPT_COURSE_TESTS: Readonly<Record<PromptCourseLessonId, readonly CourseTest[]>> = {
  "prompt-types": [
    { call: "PROMPT_SECTION_IDS.length", expected: { kind: "value", value: 6 }, why: "Role, task, context, constraints, examples, output format.", run: () => PROMPT_SECTION_IDS.length },
    { call: "PROMPT_SECTION_IDS[0]", expected: { kind: "value", value: "role" }, why: "The array fixes the assembly order; role comes first.", run: () => PROMPT_SECTION_IDS[0] },
    { call: "PROMPT_SECTION_HEADINGS.outputFormat", expected: { kind: "value", value: "OUTPUT FORMAT" }, why: "The id is camelCase for code; the heading is what the model reads.", run: () => PROMPT_SECTION_HEADINGS.outputFormat },
    { call: "buildPrompt({ task: \"T\" })", expected: { kind: "value", value: "TASK\nT" }, why: "Every property of PromptConfig is optional, so a config with only a task is valid.", run: () => buildPrompt({ task: "T" }) },
  ],
  "assembling-prompts": [
    { call: "normalizeContent(\"  a\\r\\nb  \")", expected: { kind: "value", value: "a\nb" }, why: "Trims both ends and turns \\r\\n into \\n; the inner line break stays.", run: () => normalizeContent("  a\r\nb  ") },
    { call: "normalizeContent(undefined)", expected: { kind: "value", value: "" }, why: "A missing component becomes the empty string.", run: () => normalizeContent(undefined) },
    { call: "renderSection({ id: \"task\", heading: \"TASK\", content: \"T\" })", expected: { kind: "value", value: "TASK\nT" }, why: "Heading, newline, content.", run: () => renderSection({ id: "task", heading: "TASK", content: "T" }) },
    { call: "buildPrompt({ outputFormat: \"F\", role: \"R\" })", expected: { kind: "value", value: "ROLE\nR\n\nOUTPUT FORMAT\nF" }, why: "Order comes from PROMPT_SECTION_IDS, not from the object; sections are joined with a blank line.", run: () => buildPrompt({ outputFormat: "F", role: "R" }) },
    { call: "buildPrompt({ task: \"T\", context: \"   \" })", expected: { kind: "value", value: "TASK\nT" }, why: "A whitespace-only section is filtered out.", run: () => buildPrompt({ task: "T", context: "   " }) },
    { call: "promptSections(SQL_PROMPT).length", expected: { kind: "value", value: 5 }, why: "The SQL example's examples component is empty.", run: () => promptSections(SQL_PROMPT).length },
    { call: "buildPrompt({})", expected: { kind: "value", value: "" }, why: "No sections: joining an empty array gives \"\".", run: () => buildPrompt({}) },
  ],
  "counting-and-validation": [
    { call: "textStats(\"café 🙂\")", expected: { kind: "value", value: { characters: 6, lines: 1 } }, why: "Six code points, although \"café 🙂\".length is 7 (the emoji is two UTF-16 units).", run: () => textStats("café 🙂") },
    { call: "textStats(\"\")", expected: { kind: "value", value: { characters: 0, lines: 0 } }, why: "Empty text has no lines.", run: () => textStats("") },
    { call: "validatePrompt(SQL_PROMPT).length", expected: { kind: "value", value: 0 }, why: "The running example has a task and an output format.", run: () => validatePrompt(SQL_PROMPT).length },
    { call: "validatePrompt(SQL_PROMPT, [\"task\"])[0].code", expected: { kind: "value", value: "missing-task" }, why: "An excluded task counts as missing.", run: () => validatePrompt(SQL_PROMPT, ["task"])[0]?.code },
    { call: "validatePrompt({ task: \"T\" })[0].severity", expected: { kind: "value", value: "warning" }, why: "No output format is a warning, not an error.", run: () => validatePrompt({ task: "T" })[0]?.severity },
  ],
  ablation: [
    { call: "ablatePrompt(SQL_PROMPT, [\"constraints\"]).removed.map(s => s.id)", expected: { kind: "value", value: ["constraints"] }, why: "One non-empty component excluded.", run: () => ablatePrompt(SQL_PROMPT, ["constraints"]).removed.map((s) => s.id) },
    { call: "ablatePrompt(SQL_PROMPT, [\"examples\"]).removed.length", expected: { kind: "value", value: 0 }, why: "Examples are empty, so excluding them removes nothing.", run: () => ablatePrompt(SQL_PROMPT, ["examples"]).removed.length },
    { call: "modified contains \"salary\"?", expected: { kind: "value", value: true }, why: "Removing constraints still leaves the schema, which names the salary column.", run: () => ablatePrompt(SQL_PROMPT, ["constraints"]).modified.includes("salary") },
    { call: "partitionSections(SQL_PROMPT, [\"role\"]).map(p => p.length)", expected: { kind: "value", value: [4, 1] }, why: "Five non-empty sections: four kept, one removed.", run: () => partitionSections(SQL_PROMPT, ["role"]).map((part) => part.length) },
  ],
  "react-builder": [
    { call: "deriveView(initialPromptState()).includedCount", expected: { kind: "value", value: 5 }, why: "The SQL preset has five non-empty components.", run: () => deriveView(initialPromptState()).includedCount },
    { call: "reduce(state, toggle constraints).excluded", expected: { kind: "value", value: ["constraints"] }, why: "Toggling adds the id to the excluded list.", run: () => promptBuilderReducer(initialPromptState(), { type: "toggle", id: "constraints" }).excluded },
    { call: "toggle constraints twice", expected: { kind: "value", value: [] }, why: "Toggling again filters it out.", run: () => { const once = promptBuilderReducer(initialPromptState(), { type: "toggle", id: "constraints" }); return promptBuilderReducer(once, { type: "toggle", id: "constraints" }).excluded; } },
    { call: "edit leaves the old state unchanged", expected: { kind: "value", value: "Retrieve employees in Engineering." }, why: "The reducer returns a new object; the previous state is never mutated.", run: () => { const before = initialPromptState(); promptBuilderReducer(before, { type: "edit", id: "task", text: "x" }); return before.sections.task; } },
    { call: "reset after editing", expected: { kind: "value", value: true }, why: "Reset rebuilds the current preset from scratch.", run: () => { const edited = promptBuilderReducer(initialPromptState("support"), { type: "edit", id: "task", text: "" }); return JSON.stringify(promptBuilderReducer(edited, { type: "reset" })) === JSON.stringify(initialPromptState("support")); } },
  ],
  "unit-testing": [
    { call: "buildPrompt is deterministic", expected: { kind: "value", value: true }, why: "A pure function: same input, same output, every time.", run: () => buildPrompt(SQL_PROMPT, ["role"]) === buildPrompt(SQL_PROMPT, ["role"]) },
    { call: "buildPrompt does not mutate its input", expected: { kind: "value", value: true }, why: "No side effects: the config is unchanged afterwards.", run: () => { const before = JSON.stringify(SQL_PROMPT); buildPrompt(SQL_PROMPT, ["task"]); return JSON.stringify(SQL_PROMPT) === before; } },
    { call: "buildPrompt({ context: \"a\\n\\nb\" })", expected: { kind: "value", value: "CONTEXT\na\n\nb" }, why: "Multi-line content keeps its inner blank line.", run: () => buildPrompt({ context: "a\n\nb" }) },
  ],
};

export const MESSAGE_COURSE_TESTS: Readonly<Record<MessageCourseLessonId, readonly CourseTest[]>> = {
  "message-types": [
    { call: "createMessage(\"m1\", \"user\", \"Hi\")", expected: { kind: "value", value: { id: "m1", role: "user", content: "Hi" } }, why: "A text message has id, role and content only.", run: () => createMessage("m1", "user", "Hi") },
    { call: "createMessage(\"m2\", \"tool\", \"3 rows\")", expected: { kind: "value", value: { id: "m2", role: "tool", content: "3 rows", toolCallId: "call_m2" } }, why: "The tool variant of the union also needs a toolCallId.", run: () => createMessage("m2", "tool", "3 rows") },
  ],
  "creating-messages": [
    { call: "messageId(5)", expected: { kind: "value", value: "m5" }, why: "IDs come from a counter.", run: () => messageId(5) },
    { call: "IDs after add, remove, add", expected: { kind: "value", value: ["m1", "m2", "m3", "m4", "m6"] }, why: "The counter only increases, so the removed m5 is never reused.", run: () => { let s = messageBuilderReducer(initialMessageState(), { type: "add", role: "user" }); s = messageBuilderReducer(s, { type: "remove", id: "m5" }); s = messageBuilderReducer(s, { type: "add", role: "user" }); return ids(s.messages); } },
  ],
  "immutable-updates": [
    { call: "ids(moveMessage(conversation, \"m3\", -1))", expected: { kind: "value", value: ["m1", "m3", "m2", "m4"] }, why: "m3 swaps with its upper neighbour.", run: () => ids(moveMessage(conversation(), "m3", -1)) },
    { call: "ids(moveMessage(conversation, \"m1\", -1))", expected: { kind: "value", value: ["m1", "m2", "m3", "m4"] }, why: "The first message cannot move up.", run: () => ids(moveMessage(conversation(), "m1", -1)) },
    { call: "ids(removeMessage(conversation, \"m2\"))", expected: { kind: "value", value: ["m1", "m3", "m4"] }, why: "filter keeps every other message.", run: () => ids(removeMessage(conversation(), "m2")) },
    { call: "editContent returns a new array", expected: { kind: "value", value: true }, why: "The original array is not the result, and its message is unchanged.", run: () => { const original = conversation(); const edited = editContent(original, "m2", "x"); return edited !== original && original[1]?.content === SQL_CONVERSATION[1]?.content; } },
    { call: "changeRole(conversation, \"m3\", \"tool\")[2].role", expected: { kind: "value", value: "tool" }, why: "Role changes keep id and content.", run: () => changeRole(conversation(), "m3", "tool")[2]?.role },
  ],
  "builder-state": [
    { call: "ids(requestMessages(conversation, true))", expected: { kind: "value", value: ["m1", "m2", "m3", "m4"] }, why: "With history, everything is sent.", run: () => ids(requestMessages(conversation(), true)) },
    { call: "ids(requestMessages(conversation, false))", expected: { kind: "value", value: ["m1", "m4"] }, why: "Without history: the system instruction and the latest user message.", run: () => ids(requestMessages(conversation(), false)) },
    { call: "deriveMessageView(history off).comparison.onlyWithHistory ids", expected: { kind: "value", value: ["m2", "m3"] }, why: "The salary instruction and the acknowledgement exist only with history.", run: () => ids(deriveMessageView(messageBuilderReducer(initialMessageState(), { type: "history", include: false })).comparison.onlyWithHistory) },
  ],
  "validation-and-json": [
    { call: "validateMessages(conversation).length", expected: { kind: "value", value: 0 }, why: "The lesson's conversation follows every rule.", run: () => validateMessages(conversation()).length },
    { call: "validateMessages([])[0].code", expected: { kind: "value", value: "no-messages" }, why: "A request needs a message.", run: () => validateMessages([])[0]?.code },
    { call: "validateMessages([user \"\"])[0].code", expected: { kind: "value", value: "empty-content" }, why: "Empty content is an error.", run: () => validateMessages([createMessage("a", "user", "")])[0]?.code },
    { call: "serializeRequest(conversation) contains \"id\"?", expected: { kind: "value", value: false }, why: "App-only IDs are left out of the request body.", run: () => serializeRequest(conversation()).includes('"id"') },
    { call: "JSON.parse(serializeRequest([user \"Hi\"]))", expected: { kind: "value", value: { messages: [{ role: "user", content: "Hi" }] } }, why: "Valid JSON that round-trips.", run: () => JSON.parse(serializeRequest([createMessage("a", "user", "Hi")])) as unknown },
  ],
  "rendering-and-reordering": [
    { call: "announcement after moving m2 down", expected: { kind: "value", value: "Message 2 moved to position 3 of 4." }, why: "The live region tells screen-reader users where the message went.", run: () => messageBuilderReducer(initialMessageState(), { type: "move", id: "m2", direction: 1 }).announcement },
    { call: "announcement at the top edge", expected: { kind: "value", value: "Message 1 cannot move further." }, why: "A move that cannot happen is announced too.", run: () => messageBuilderReducer(initialMessageState(), { type: "move", id: "m1", direction: -1 }).announcement },
  ],
};
