/**
 * The Messages and Roles Implementation Lab. Code is never written here: lessons name snippets of
 * the real source (code-snippets.generated.ts), and every worked result below is computed by the
 * functions themselves when this module loads.
 */
import { SQL_CONVERSATION } from "../../prompt-engineering/conversation";
import { deriveMessageView, initialMessageState, messageBuilderReducer } from "../../../lib/prompting/message-builder-state";
import { changeRole, contentCharacters, createMessage, messageId, moveMessage, requestMessages, serializeRequest, validateMessages, type ChatMessage } from "../../../lib/prompting/messages";
import type { MessageCourseLessonId } from "../../../lib/prompting-course/registry";
import type { GuidedLessonContent } from "../types";

const LEARN = "/learn/messages-and-roles";
const LAB = "/learn/messages-and-roles/experiment";

const conversation: ChatMessage[] = SQL_CONVERSATION.map((m, i) => createMessage(messageId(i + 1), m.role, m.content));
const ids = (messages: readonly ChatMessage[]) => messages.map((m) => m.id).join(", ");
const afterAddRemoveAdd = (() => {
  let state = messageBuilderReducer(initialMessageState(), { type: "add", role: "user" });
  state = messageBuilderReducer(state, { type: "remove", id: "m5" });
  return messageBuilderReducer(state, { type: "add", role: "assistant" });
})();
const historyOff = deriveMessageView(messageBuilderReducer(initialMessageState(), { type: "history", include: false }));

export const MR_LESSONS: readonly GuidedLessonContent<MessageCourseLessonId>[] = [
  {
    id: "message-types",
    title: "Message types and discriminated unions",
    summary: "String literal unions, interfaces, Exclude, narrowing",
    objectives: [
      "Model message roles as a string literal union.",
      "Share fields with interface inheritance.",
      "Use a discriminated union so tool-only fields exist only on tool messages.",
    ],
    concept: [
      "Every message has an id, a role and content. Tool results need one more field: the identifier of the tool call they answer. Putting `toolCallId?: string` on every message would allow nonsense such as a user message with a tool call ID, and force every reader to check for it.",
      "A discriminated union models the two shapes exactly. `TextMessage` has a role that is anything except `\"tool\"`; `ToolMessage` has role `\"tool\"` and a required `toolCallId`. The shared `role` field is the discriminant: after checking it, TypeScript knows which shape it has.",
      "The `id` is an application detail: it identifies a message while the learner edits and reorders the list. It is never part of the request body.",
    ],
    code: [{ snippet: "message-types", caption: "Roles, the two message shapes and their union" }],
    walkthrough: [
      { snippet: "message-types", line: "export type MessageRole = (typeof MESSAGE_ROLES)[number];", explanation: "The same pattern as Prompt Fundamentals: one array, one derived union." },
      { snippet: "message-types", line: "export interface ToolMessage extends MessageBase {", explanation: "`extends` reuses `id` and `content` from the base interface." },
      { snippet: "message-types", line: '  readonly role: Exclude<MessageRole, "tool">;', explanation: "`Exclude` removes `\"tool\"` from the union, leaving the four text roles." },
      { snippet: "message-types", line: "export type ChatMessage = TextMessage | ToolMessage;", explanation: "A value is one or the other. `if (m.role === \"tool\")` narrows to `ToolMessage`, making `m.toolCallId` available." },
    ],
    dataFlow: [
      "A `<select>` produces a plain string; `isMessageRole` narrows it to `MessageRole` before it reaches the state.",
      "`createMessage` returns a `TextMessage` or a `ToolMessage` depending on the role.",
      "Every function that reads messages can switch on `role` and get the right fields.",
    ],
    worked: {
      caption: "Created by createMessage",
      rows: [
        { label: "createMessage(\"m1\", \"user\", \"Hi\")", working: "text message", result: JSON.stringify(createMessage("m1", "user", "Hi")) },
        { label: "createMessage(\"m2\", \"tool\", \"3 rows\")", working: "tool message gets a call ID", result: JSON.stringify(createMessage("m2", "tool", "3 rows")) },
      ],
    },
    concepts: [
      { name: "Discriminated union", why: "A union of object types sharing a literal field; checking that field narrows the type." },
      { name: "Interface `extends`", why: "Reuse fields without repeating them." },
      { name: "`Exclude<T, U>`", why: "A utility type removing members of U from the union T." },
      { name: "Type guard `value is MessageRole`", why: "A function whose `true` result narrows an untrusted string." },
    ],
    alternatives: [
      { option: "One interface with optional `toolCallId`", tradeOff: "Simpler to declare, but allows invalid combinations and pushes checks into every reader." },
      { option: "A class hierarchy", tradeOff: "Adds methods and `instanceof`, but plain objects serialise to JSON directly and work with React state." },
    ],
    exercises: [
      { task: "Add a `name` field that only user messages may have (some APIs use one to distinguish speakers). Where does it go?", hint: "Split `TextMessage`.", solution: "Create `UserMessage extends MessageBase { role: \"user\"; name?: string }` and narrow `TextMessage` to the other three roles; the union becomes three members, and `toRequestBody` copies `name` when present." },
    ],
    mistakes: [
      { mistake: "Trusting `event.target.value` as a role", consequence: "Any string reaches state; a guard keeps the union honest." },
      { mistake: "Sending the app's `id` to an API", consequence: "Unexpected fields may be rejected, and they leak UI details." },
    ],
    related: [{ label: "The roles in the Learn lesson", href: `${LEARN}#roles` }],
    quiz: [
      { question: "After `if (m.role === \"tool\")`, what is the type of `m`?", options: ["`ToolMessage`", "`ChatMessage`", "`TextMessage`", "`any`"], answer: 0, explanation: "The discriminant narrows the union." },
      { question: "What is `Exclude<\"a\" | \"b\" | \"c\", \"b\">`?", options: ["`\"a\" | \"c\"`", "`\"b\"`", "`never`", "`string`"], answer: 0, explanation: "It removes the listed members." },
    ],
  },
  {
    id: "creating-messages",
    title: "Creating messages with stable identifiers",
    summary: "Counter-based IDs, React keys, determinism",
    objectives: [
      "Generate unique IDs that never change and never repeat.",
      "Explain why array indexes and random IDs are poor React keys here.",
    ],
    concept: [
      "React needs a stable `key` for each item in a list, so that when the list is reordered it moves the existing elements (and their focus and cursor position) rather than re-creating them. The message's position cannot be the key: moving a message would change its key and React would treat it as a different message.",
      "Random IDs (`Math.random`, `crypto.randomUUID`) are unique, but the page is first rendered on the server and then hydrated in the browser: two different random values would make the HTML disagree. A counter stored in state is unique, stable and identical on both sides.",
      "The counter only increases. If m5 is removed, the next message is m6, never a second m5, so an old key is never reused for a new message.",
    ],
    code: [
      { snippet: "create-message", caption: "Creating a message and its ID" },
      { snippet: "message-builder-state", caption: "The counter lives in state; `add` uses and advances it" },
    ],
    walkthrough: [
      { snippet: "create-message", line: '  return role === "tool" ? { id, role, content, toolCallId: `call_${id}` } : { id, role, content };', explanation: "A conditional expression returns one shape or the other; both satisfy `ChatMessage`." },
      { snippet: "create-message", line: "  return `m${counter}`;", explanation: "A template literal turns the number into an ID string." },
      { snippet: "message-builder-state", line: "  nextId: number;", explanation: "The counter is part of state, so resetting state resets it too, deterministically." },
      { snippet: "message-builder-state", line: "      const messages = [...state.messages, createMessage(messageId(state.nextId), action.role)];", explanation: "Append a new message using the current counter; the returned state increments `nextId`." },
    ],
    dataFlow: [
      "The learner chooses a role and presses Add message.",
      "The reducer creates `m{nextId}`, appends it and increments `nextId`.",
      "React renders a new card with `key=\"m{n}\"`; existing cards keep their keys and DOM.",
    ],
    worked: {
      caption: "Computed by the reducer",
      rows: [
        { label: "initial IDs", working: "four seed messages", result: ids(initialMessageState().messages) },
        { label: "add, remove m5, add", working: "the counter never goes back", result: ids(afterAddRemoveAdd.messages) },
      ],
    },
    concepts: [
      { name: "React keys", why: "Identify list items across renders so state and DOM follow the item, not its position." },
      { name: "Hydration", why: "The browser attaches React to server HTML; values must be identical on both sides." },
      { name: "Monotonic counter", why: "Only increases, so IDs are unique for the lifetime of the state." },
    ],
    alternatives: [
      { option: "Array index as key", tradeOff: "Works for lists that never reorder; here reordering would mix up focus and input state." },
      { option: "`crypto.randomUUID()` in an event handler", tradeOff: "Fine for items created after hydration, but initial items still need deterministic IDs." },
      { option: "`useId`", tradeOff: "Stable per component instance, not per data item; used here for label ids, not message ids." },
    ],
    exercises: [
      { task: "What goes wrong if `nextId` is computed as `messages.length + 1` instead of stored?", hint: "Remove a message in the middle, then add one.", solution: "With m1–m4, removing m2 leaves three messages; the next ID would be m4, which already exists: two items share a key." },
    ],
    mistakes: [
      { mistake: "Using the index as key in a reorderable list", consequence: "Typing in one textarea after a move can appear in another message." },
      { mistake: "Generating random IDs during render", consequence: "A hydration mismatch, and new IDs on every render." },
    ],
    related: [{ label: "Add messages in the Experiment", href: `${LAB}#builder` }],
    quiz: [
      { question: "Why not use the array index as the React key here?", options: ["Reordering changes each message's index", "Indexes are numbers", "React forbids it", "It is slower"], answer: 0, explanation: "The key must follow the message, not its position." },
      { question: "After m1–m4, adding and removing m5, the next ID is…", options: ["m6", "m5", "m4", "random"], answer: 0, explanation: "The counter never decreases." },
    ],
  },
  {
    id: "immutable-updates",
    title: "Immutable array updates",
    summary: "map, filter, spread, swapping with destructuring",
    objectives: [
      "Edit, remove and reorder array items without mutating the array.",
      "Swap two elements with array destructuring.",
      "Handle edge cases: unknown IDs and moves past either end.",
    ],
    concept: [
      "React decides whether to re-render by comparing references: a changed list must be a new array. Every update function therefore returns a new array and leaves its input untouched. Messages that did not change are reused as they are, which is cheap and lets React skip them.",
      "Edits use `map` (replace one element), removal uses `filter` (keep the others) and reordering copies the array and swaps two positions. Edge cases return an unchanged copy instead of throwing: the UI disables the buttons at the ends anyway, and a no-op is the safest response to a stale click.",
    ],
    code: [{ snippet: "update-messages", caption: "Edit, change role, set call ID, remove, move" }],
    walkthrough: [
      { snippet: "update-messages", line: "  return messages.map((m) => (m.id === id ? { ...m, content } : m));", explanation: "Copy the matching message with new content; return every other message unchanged." },
      { snippet: "update-messages", line: "  return messages.filter((m) => m.id !== id);", explanation: "Removal: keep every message except one." },
      { snippet: "update-messages", line: "  if (from === -1 || to < 0 || to >= messages.length) return [...messages];", explanation: "Unknown ID or a move past either end: return a copy with nothing changed." },
      { snippet: "update-messages", line: "  [next[from], next[to]] = [next[to] as ChatMessage, next[from] as ChatMessage]; // swap by array destructuring", explanation: "Destructuring assignment swaps two elements of the copy without a temporary variable. The `as` casts tell TypeScript the indexes are valid, which the guard above ensured." },
    ],
    dataFlow: [
      "A button dispatches `{ type: \"move\", id, direction }`.",
      "`moveMessage` finds the index, checks bounds, copies the array and swaps two elements.",
      "The new array goes into new state; React re-renders and moves the two cards (same keys, new order).",
    ],
    worked: {
      caption: "Computed by the update functions",
      rows: [
        { label: "moveMessage(conversation, \"m3\", -1)", working: "swap positions 2 and 3", result: ids(moveMessage(conversation, "m3", -1)) },
        { label: "moveMessage(conversation, \"m4\", 1)", working: "already last", result: ids(moveMessage(conversation, "m4", 1)) },
        { label: "changeRole(…, \"m3\", \"tool\")[2]", working: "becomes a tool message", result: JSON.stringify(changeRole(conversation, "m3", "tool")[2]) },
      ],
    },
    concepts: [
      { name: "Immutability", why: "Never change an existing array or object; create a new one. React's change detection depends on it." },
      { name: "Spread `...`", why: "Copies an array or object shallowly." },
      { name: "Destructuring assignment", why: "`[a, b] = [b, a]` swaps values." },
      { name: "Structural sharing", why: "Unchanged items are reused, so updates cost O(n) references, not deep copies." },
    ],
    complexity: {
      time: "O(n) per update, where n is the number of messages: each function visits or copies the array once.",
      auxiliary: "O(1) beyond the result: no extra structures besides the new array.",
      total: "O(n): the returned array of n references; message objects are shared, not copied (except the one changed).",
      note: "Content strings are never copied, only referenced, so the cost does not depend on message length.",
    },
    alternatives: [
      { option: "Mutating with `splice` and `push`", tradeOff: "Fewer allocations, but React would see the same array reference and might not re-render." },
      { option: "Immer", tradeOff: "Lets you write mutations that produce immutable results; a dependency not needed for five small functions." },
      { option: "`Array.prototype.toSpliced` / `with`", tradeOff: "Newer immutable methods; `with` could replace the swap, but `map`/`filter` are clearer to beginners and universally supported." },
    ],
    exercises: [
      { task: "Write `duplicateMessage(messages, id, newId)` that inserts a copy right after the original.", hint: "`flatMap` can return one or two items per element.", solution: "`messages.flatMap((m) => (m.id === id ? [m, { ...m, id: newId }] : [m]))`." },
    ],
    mistakes: [
      { mistake: "`messages[i].content = text` in a handler", consequence: "The array reference is unchanged, so the UI may not update, and earlier states are corrupted." },
      { mistake: "Throwing on a move past the end", consequence: "A double click on a button that just became disabled could crash the page." },
    ],
    related: [{ label: "Reorder messages in the Experiment", href: `${LAB}#builder` }],
    quiz: [
      { question: "Which method removes one message immutably?", options: ["`filter`", "`splice`", "`pop`", "`shift`"], answer: 0, explanation: "The others mutate the array." },
      { question: "What does `moveMessage(list, firstId, -1)` return?", options: ["An unchanged copy", "An error", "The list reversed", "`undefined`"], answer: 0, explanation: "Moves past either end are no-ops." },
    ],
  },
  {
    id: "builder-state",
    title: "Component state and derived requests",
    summary: "useReducer, deriving the request, history on and off",
    objectives: [
      "Keep the conversation in a reducer with typed actions.",
      "Derive the request, JSON, counts and issues from state.",
      "Implement “include history” as a pure selection.",
    ],
    concept: [
      "The Message Builder's state holds the messages, the ID counter, the history switch and a sentence for screen readers. That is all. Which messages are sent, the JSON, the character count and the validation issues are derived from it by `deriveMessageView` on every render.",
      "“Include history” does not delete anything. It is a selection over the same list: with history, every message is sent; without it, only system and developer instructions and the latest user message. Switching it back restores the request instantly, because nothing was lost.",
      "This mirrors the lesson's point: an earlier instruction influences a response only if the request contains it. `requestMessages(…, false)` is exactly the request in which “Do not include employee salaries” no longer exists.",
    ],
    code: [
      { snippet: "request-messages", caption: "Selecting what a request contains" },
      { snippet: "message-builder-view", caption: "Everything the UI shows, derived" },
      { snippet: "message-use-reducer", caption: "Connecting the reducer to the component" },
    ],
    walkthrough: [
      { snippet: "request-messages", line: '  const lastUser = messages.findLastIndex((m) => m.role === "user");', explanation: "`findLastIndex` searches from the end; -1 if there is no user message." },
      { snippet: "request-messages", line: '  return messages.filter((m, i) => m.role === "system" || m.role === "developer" || i === lastUser);', explanation: "Keep instructions anywhere in the list, plus the one latest user message, in their original order." },
      { snippet: "message-builder-view", line: "    isSent: Object.fromEntries(state.messages.map((m) => [m.id, sent.includes(m)])),", explanation: "A plain object from message ID to a boolean, built from [key, value] pairs. `includes` compares references: the selected messages are the same objects." },
      { snippet: "message-use-reducer", line: "  const [state, dispatch] = useReducer(messageBuilderReducer, undefined, initialMessageState);", explanation: "With an `init` function and no argument for it, React calls `initialMessageState()` once." },
    ],
    dataFlow: [
      "The history checkbox dispatches `{ type: \"history\", include }`.",
      "The reducer flips `includeHistory` and sets an announcement.",
      "`deriveMessageView` selects the sent messages, serialises them, counts characters and validates.",
      "The cards show “not sent without history”, the JSON panel and the comparison update together.",
    ],
    worked: {
      caption: "Computed by requestMessages and deriveMessageView",
      rows: [
        { label: "requestMessages(conversation, true)", working: "everything", result: ids(requestMessages(conversation, true)) },
        { label: "requestMessages(conversation, false)", working: "system + latest user", result: ids(requestMessages(conversation, false)) },
        { label: "only with history", working: "the salary instruction and the acknowledgement", result: ids(historyOff.comparison.onlyWithHistory) },
        { label: "characters: with / without", working: "contentCharacters", result: `${contentCharacters(requestMessages(conversation, true))} / ${contentCharacters(requestMessages(conversation, false))}` },
      ],
    },
    concepts: [
      { name: "`useReducer` with lazy initialisation", why: "`useReducer(reducer, arg, init)` builds the initial state once." },
      { name: "Derived values", why: "Computed from state during render; never stale, never duplicated." },
      { name: "`Object.fromEntries`", why: "Builds a plain object from [key, value] pairs (used instead of a Map, per project conventions)." },
      { name: "Reference equality", why: "Selection keeps the same objects, so membership checks are by identity." },
    ],
    complexity: {
      time: "O(n) for the selection and serialisation, plus O(n²) reference checks in `isSent` and `onlyWithHistory` (`includes` inside `map`), where n is the number of messages.",
      auxiliary: "O(n) for the selected arrays and the lookup object.",
      total: "O(n + c), where c is the total content length: the JSON string repeats the content.",
      note: "Conversations here have a handful of messages, so the quadratic membership check is simpler than building an index and costs nothing noticeable.",
    },
    alternatives: [
      { option: "Deleting history messages when the box is unticked", tradeOff: "Loses data; selection keeps it and makes the switch reversible." },
      { option: "Storing `json` in state", tradeOff: "Would have to be updated by every action; deriving it cannot go stale." },
      { option: "React context for the conversation", tradeOff: "Worth it when distant components need the state; here everything lives in one component tree." },
    ],
    exercises: [
      { task: "Add a “keep last N turns” mode: instructions plus the last N non-instruction messages.", hint: "Filter instructions and the rest separately, then restore the original order.", solution: "Find the indexes of non-instruction messages, keep the last N of them, then `messages.filter((m, i) => isInstruction(m) || kept.includes(i))`." },
    ],
    mistakes: [
      { mistake: "Validating the full list instead of what is sent", consequence: "Warnings describe a request that will not be made." },
      { mistake: "Dropping the system instruction with history", consequence: "The application's rules disappear along with old turns." },
    ],
    related: [
      { label: "Compare with and without history", href: `${LAB}#compare` },
      { label: "Conversation history in the Learn lesson", href: `${LEARN}#conversation-history` },
    ],
    quiz: [
      { question: "Without history, which messages does the lesson's conversation send?", options: ["The system instruction and the last user message", "Only the last user message", "All four", "The first two"], answer: 0, explanation: "Instructions are always kept." },
      { question: "Why is “include history” a selection rather than a deletion?", options: ["So switching back restores the request without losing data", "Deletion is impossible", "To make the JSON longer", "React requires it"], answer: 0, explanation: "Nothing is lost; the request is recomputed." },
    ],
  },
  {
    id: "validation-and-json",
    title: "Validating a conversation and serialising JSON",
    summary: "Rules most APIs share, JSON.stringify, provider differences",
    objectives: [
      "Check a conversation against common API rules and report issues with severity.",
      "Serialise messages to pretty-printed JSON without app-only fields.",
      "Explain why the output is not a universal provider request.",
    ],
    concept: [
      "Most chat APIs share a few rules: at least one message, no empty content, a user message to answer, tool results that answer a call. Some also expect system instructions only at the start. `validateMessages` checks these and returns issues as data, errors first, so the UI can show them all.",
      "Serialisation maps each message to the fields a request needs (role, content and, for tool results, the call ID) and leaves out the app's `id`. `JSON.stringify(value, null, 2)` indents by two spaces for reading.",
      "The result is a teaching format. Real providers differ in role names, where system instructions go and how tool results are shaped, so production code has a small translation function per provider rather than one universal JSON.",
    ],
    code: [
      { snippet: "validate-messages", caption: "Validation as data" },
      { snippet: "serialize-request", caption: "The educational request body" },
    ],
    walkthrough: [
      { snippet: "validate-messages", line: "  let conversationStarted = false;", explanation: "A single pass with one flag: once a user, assistant or tool message appears, a later system or developer message gets a warning." },
      { snippet: "validate-messages", line: "  return [...errors, ...warnings];", explanation: "Errors first, each group in message order." },
      { snippet: "serialize-request", line: "  return JSON.stringify(toRequestBody(messages), null, 2);", explanation: "The second argument (a replacer) is unused; the third sets two-space indentation." },
    ],
    dataFlow: [
      "`deriveMessageView` passes the sent messages to `validateMessages` and `serializeRequest`.",
      "Issues render as a list; the JSON renders in a `<pre>` and is copied by the Copy button.",
      "Nothing is sent anywhere: the JSON is for reading and copying.",
    ],
    worked: {
      caption: "Computed by validateMessages and serializeRequest",
      rows: [
        { label: "validateMessages(conversation)", working: "follows every rule", result: `${validateMessages(conversation).length} issues` },
        { label: "validateMessages([user \"\"])", working: "empty content", result: validateMessages([createMessage("a", "user", "")]).map((i) => i.code).join(", ") },
        { label: "serializeRequest(conversation).length", working: "UTF-16 code units of the JSON text", result: String(serializeRequest(conversation).length) },
      ],
    },
    concepts: [
      { name: "`JSON.stringify(value, replacer, space)`", why: "Converts plain objects to JSON; `space` pretty-prints." },
      { name: "Mapping to a request shape", why: "A separate function decides what leaves the app, so internal fields never leak." },
      { name: "Errors versus warnings", why: "Errors make a request invalid; warnings flag likely mistakes some providers reject." },
    ],
    complexity: {
      time: "O(n + c): one pass over n messages, and serialisation proportional to total content length c.",
      auxiliary: "O(n) for issue lists and the mapped request objects.",
      total: "O(n + c) including the JSON string.",
      note: "",
    },
    alternatives: [
      { option: "A provider SDK's types", tradeOff: "Exact for one provider, but ties the course to it and would add a dependency; out of scope for this milestone." },
      { option: "A JSON Schema validator", tradeOff: "Good for checking shapes from untrusted sources; the rules here are about order and meaning, which schemas express poorly." },
    ],
    exercises: [
      { task: "Write `toAnthropicStyle(messages)` that moves system messages into a separate `system` string and keeps user and assistant messages in `messages`. What should happen to tool results?", hint: "Check the provider's documentation for where tool results go.", solution: "Join system contents into `system`; map user/assistant to `{ role, content }`. Tool results must become content blocks inside a user message with the matching tool-use ID, which needs the assistant's tool call too, a reminder that formats really differ." },
    ],
    mistakes: [
      { mistake: "Sending one JSON shape to every provider", consequence: "Requests are rejected or, worse, silently misread." },
      { mistake: "Serialising React state directly", consequence: "App-only fields such as IDs leak into the request." },
    ],
    related: [{ label: "See the JSON update in the Experiment", href: `${LAB}#builder` }],
    quiz: [
      { question: "What does `JSON.stringify(x, null, 2)`'s `2` do?", options: ["Indents by two spaces", "Limits depth to 2", "Keeps two decimals", "Repeats twice"], answer: 0, explanation: "The third argument is the indentation." },
      { question: "Why is `id` not in the JSON?", options: ["It only exists for the UI", "JSON cannot hold strings", "It is secret", "Validation removes it"], answer: 0, explanation: "`toRequestBody` copies only request fields." },
    ],
  },
  {
    id: "rendering-and-reordering",
    title: "Dynamic rendering and accessible reordering",
    summary: "Rendering by role, focus management, live regions, tests",
    objectives: [
      "Render a different form for each message role from the same data.",
      "Reorder with buttons, keeping keyboard focus in place.",
      "Announce changes to screen readers with a live region.",
    ],
    concept: [
      "Each card is rendered from its message: the role decides the colour, the label and whether a tool-call field appears. This is dynamic rendering: the same component produces different UI from different data, with no per-role component to keep in sync.",
      "Reordering uses Up and Down buttons rather than drag and drop. Buttons work with a keyboard, a switch device and a screen reader, and their labels say exactly what will happen (“Move message 3 up to position 2”). After a move, React re-renders the list; an effect then puts focus back on the button that was pressed, so pressing Up repeatedly keeps moving the same message. At the top, where Up becomes disabled, focus moves to Down instead of being lost.",
      "A visually hidden live region reads out the reducer's announcement (“Message 3 moved to position 2 of 4”), because a reorder is otherwise silent for someone who cannot see the list change.",
    ],
    code: [
      { snippet: "message-card", caption: "One card, rendered from its message" },
      { snippet: "focus-after-move", caption: "Restoring focus after the list changes" },
      { snippet: "tests-immutable-updates", caption: "Tests for the update functions (lib/prompting/messages.test.ts)" },
    ],
    walkthrough: [
      { snippet: "message-card", line: '            if (isMessageRole(event.target.value)) dispatch({ type: "role", id: message.id, role: event.target.value });', explanation: "Narrow the select's string with the type guard before dispatching, so state only ever holds valid roles." },
      { snippet: "message-card", line: "            aria-label={`Move message ${number} up to position ${number - 1}`}", explanation: "The accessible name states the action and its result, not just “Up”." },
      { snippet: "message-card", line: '      {message.role === "tool" && (', explanation: "Conditional rendering: only tool messages get the call ID field, matching the discriminated union." },
      { snippet: "focus-after-move", line: "    if (element instanceof HTMLButtonElement && element.disabled) {", explanation: "A disabled button cannot take focus; fall back to its partner." },
      { snippet: "tests-immutable-updates", line: "    expect(edited[0]).toBe(conversation[0]); // untouched messages are reused, not copied", explanation: "A test of structural sharing: unchanged messages are the very same objects." },
    ],
    dataFlow: [
      "The learner presses “Move message 3 up”.",
      "The handler records the focus target in a ref and dispatches the move; the reducer returns the new order and an announcement.",
      "React re-renders: cards keep their keys, so DOM nodes move rather than being recreated.",
      "The effect runs after the commit, focuses the same Up button (or Down at the top), and the live region reads the announcement.",
    ],
    worked: {
      caption: "Computed by the reducer",
      rows: [
        { label: "move m2 down: order", working: "swap positions 2 and 3", result: ids(messageBuilderReducer(initialMessageState(), { type: "move", id: "m2", direction: 1 }).messages) },
        { label: "move m2 down: announcement", working: "for the live region", result: messageBuilderReducer(initialMessageState(), { type: "move", id: "m2", direction: 1 }).announcement },
      ],
    },
    concepts: [
      { name: "Dynamic rendering", why: "UI chosen from data at render time: conditional JSX, mapped lists, per-role styles." },
      { name: "`useEffect` without dependencies", why: "Runs after every commit; used here only to touch the DOM (focus), never to set state." },
      { name: "Refs", why: "`useRef` holds DOM elements and the pending focus target without causing renders." },
      { name: "ARIA live regions", why: "`aria-live=\"polite\"` reads changes when the screen reader is idle." },
      { name: "Accessible names", why: "`aria-label` gives icon-like buttons a precise spoken name." },
    ],
    alternatives: [
      { option: "Drag and drop", tradeOff: "Fast with a mouse, but needs a separate keyboard mode and a library to be accessible; buttons work for everyone." },
      { option: "A “position” number input", tradeOff: "Moves far in one step, but is harder to understand and validate." },
      { option: "Setting focus state with `useState`", tradeOff: "Triggers an extra render; a ref plus an effect touches only the DOM." },
    ],
    exercises: [
      { task: "Add “Move to top” and “Move to bottom” buttons. What do the reducer, the labels and the focus logic need?", hint: "Reuse the immutable pattern: remove, then insert.", solution: "A `moveTo` action using `[m, ...rest]` or `[...rest, m]`; labels “Move message 3 to the top”; focus the same button, falling back when it becomes disabled; an announcement with the new position." },
    ],
    mistakes: [
      { mistake: "Icon-only buttons named “↑”", consequence: "Screen readers announce “up arrow”, with no message or destination." },
      { mistake: "Letting focus fall to the page body after a move", consequence: "Keyboard users must tab back through the whole list." },
    ],
    related: [{ label: "Try keyboard reordering", href: `${LAB}#builder` }],
    quiz: [
      { question: "Why do the move buttons say “Move message 3 up to position 2”?", options: ["Screen-reader users hear exactly what will happen", "It is required by React", "For search engines", "To fill space"], answer: 0, explanation: "The accessible name should describe the action and its result." },
      { question: "Why is the pending focus target a ref rather than state?", options: ["Setting it must not cause another render", "Refs are faster to type", "State cannot hold objects", "Effects cannot read state"], answer: 0, explanation: "The effect reads it after the commit caused by the move." },
    ],
  },
];

export const MR_INTRODUCTION = {
  problem: [
    "The Experiment edits, reorders and serialises a conversation. This lab shows the TypeScript and React code behind it, line by line.",
    "Every function shown runs on this page and in the Experiment. Snippets are extracted from the source at build time and checked by a test.",
  ],
  build: ["Message types as a discriminated union", "Stable IDs and immutable updates", "A reducer, derived requests, validation and JSON", "Accessible rendering and reordering, with tests"],
};
