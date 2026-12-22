/**
 * A provider-neutral, educational representation of chat messages, and pure functions that
 * create, edit, reorder, validate and serialise them for the Messages and Roles module.
 *
 * Real providers differ: role names, where system instructions go and what metadata a tool result
 * needs all vary. Nothing here is sent anywhere. The JSON is not a complete request for any
 * provider: a text-only subset (system, user and assistant messages with string content) happens
 * to match the shape of some providers' message arrays, but a real request also needs fields such
 * as the model, and tool results and system instructions are shaped differently per provider.
 */
import { textStats } from "./prompt-builder";

// #region message-types
/** The roles this playground illustrates. Providers may use fewer, more or other names. */
export const MESSAGE_ROLES = ["system", "developer", "user", "assistant", "tool"] as const;
export type MessageRole = (typeof MESSAGE_ROLES)[number];

/** Fields every message has. `id` exists only in the app (React keys, editing); it is never sent. */
interface MessageBase {
  readonly id: string;
  readonly content: string;
}

/** A message from the application, the person or the model. */
export interface TextMessage extends MessageBase {
  readonly role: Exclude<MessageRole, "tool">;
}

/** A tool's output, returned to the model. It must name the tool call it answers. */
export interface ToolMessage extends MessageBase {
  readonly role: "tool";
  readonly toolCallId: string;
}

/**
 * A discriminated union: `role` is the discriminant. After `if (m.role === "tool")`, TypeScript
 * knows `m` is a ToolMessage and allows `m.toolCallId`; for any other role the property does not exist.
 */
export type ChatMessage = TextMessage | ToolMessage;
// #endregion

export const ROLE_LABELS: Readonly<Record<MessageRole, string>> = {
  system: "System",
  developer: "Developer",
  user: "User",
  assistant: "Assistant",
  tool: "Tool result",
};

/** Type guard for untrusted strings, e.g. the value of a <select>. */
export function isMessageRole(value: string): value is MessageRole {
  return (MESSAGE_ROLES as readonly string[]).includes(value);
}

// #region create-message
/** A new message. A tool message gets a placeholder call ID derived from its own ID. */
export function createMessage(id: string, role: MessageRole, content = ""): ChatMessage {
  return role === "tool" ? { id, role, content, toolCallId: `call_${id}` } : { id, role, content };
}

/** IDs come from a counter kept in state, so they are stable, unique and identical on server and client. */
export function messageId(counter: number): string {
  return `m${counter}`;
}
// #endregion

// #region update-messages
/** Every update returns a new array and leaves the input untouched (immutable updates). */
export function editContent(messages: readonly ChatMessage[], id: string, content: string): ChatMessage[] {
  return messages.map((m) => (m.id === id ? { ...m, content } : m));
}

/** Changing role keeps id and content. Becoming a tool message adds a call ID; leaving tool drops it. */
export function changeRole(messages: readonly ChatMessage[], id: string, role: MessageRole): ChatMessage[] {
  return messages.map((m) => {
    if (m.id !== id || m.role === role) return m;
    if (role === "tool") return { id: m.id, role, content: m.content, toolCallId: `call_${m.id}` };
    return { id: m.id, role, content: m.content };
  });
}

export function setToolCallId(messages: readonly ChatMessage[], id: string, toolCallId: string): ChatMessage[] {
  return messages.map((m) => (m.id === id && m.role === "tool" ? { ...m, toolCallId } : m));
}

export function removeMessage(messages: readonly ChatMessage[], id: string): ChatMessage[] {
  return messages.filter((m) => m.id !== id);
}

/** Swaps a message with its neighbour. Moving past either end, or an unknown id, changes nothing. */
export function moveMessage(messages: readonly ChatMessage[], id: string, direction: -1 | 1): ChatMessage[] {
  const from = messages.findIndex((m) => m.id === id);
  const to = from + direction;
  if (from === -1 || to < 0 || to >= messages.length) return [...messages];
  const next = [...messages];
  [next[from], next[to]] = [next[to] as ChatMessage, next[from] as ChatMessage]; // swap by array destructuring
  return next;
}
// #endregion

// #region request-messages
/**
 * The messages a request would contain. With history, all of them. Without history, the
 * instruction messages (system, developer, wherever they appear) and only the latest user message:
 * the earlier turns, and anything they said, are not sent. This is the module's teaching definition:
 * assistant turns and tool results are history too, so a conversation that ends with a tool result
 * loses it here. Real tool loops must keep each assistant tool call together with its result.
 */
export function requestMessages(messages: readonly ChatMessage[], includeHistory: boolean): ChatMessage[] {
  if (includeHistory) return [...messages];
  const lastUser = messages.findLastIndex((m) => m.role === "user");
  return messages.filter((m, i) => m.role === "system" || m.role === "developer" || i === lastUser);
}

/** Total characters of message content (code points). Not tokens, and not the size of a real request. */
export function contentCharacters(messages: readonly ChatMessage[]): number {
  return messages.reduce((total, m) => total + textStats(m.content).characters, 0);
}
// #endregion

// #region validate-messages
export type MessageIssueCode =
  | "no-messages"
  | "empty-content"
  | "missing-tool-call-id"
  | "duplicate-tool-call-id"
  | "no-user-message"
  | "last-not-user"
  | "late-instruction"
  | "orphan-tool-result";

export interface MessageIssue {
  code: MessageIssueCode;
  severity: "error" | "warning";
  /** The message the issue is about, if any. */
  messageId?: string;
  message: string;
}

/** Checks a conversation against rules most chat APIs share. Errors first, then warnings, in message order. */
export function validateMessages(messages: readonly ChatMessage[]): MessageIssue[] {
  if (messages.length === 0) return [{ code: "no-messages", severity: "error", message: "A request needs at least one message." }];
  const errors: MessageIssue[] = [];
  const warnings: MessageIssue[] = [];
  let conversationStarted = false;

  messages.forEach((m, i) => {
    const position = `Message ${i + 1}`;
    if (m.content.trim() === "") errors.push({ code: "empty-content", severity: "error", messageId: m.id, message: `${position} (${ROLE_LABELS[m.role]}) is empty.` });
    if (m.role === "tool") {
      if (m.toolCallId.trim() === "") errors.push({ code: "missing-tool-call-id", severity: "error", messageId: m.id, message: `${position} is a tool result without a tool call ID, so it cannot be matched to the call it answers.` });
      const firstWithId = messages.findIndex((other) => other.role === "tool" && other.toolCallId.trim() !== "" && other.toolCallId === m.toolCallId);
      if (firstWithId !== -1 && firstWithId < i) {
        warnings.push({ code: "duplicate-tool-call-id", severity: "warning", messageId: m.id, message: `${position} answers tool call ${m.toolCallId}, which message ${firstWithId + 1} already answers. Each tool call has exactly one result.` });
      }
      if (messages[i - 1]?.role !== "assistant" && messages[i - 1]?.role !== "tool") {
        warnings.push({ code: "orphan-tool-result", severity: "warning", messageId: m.id, message: `${position} is a tool result that does not follow an assistant turn. In real APIs a tool result answers a tool call the assistant made.` });
      }
    }
    if (m.role === "system" || m.role === "developer") {
      if (conversationStarted) warnings.push({ code: "late-instruction", severity: "warning", messageId: m.id, message: `${position} is a ${m.role} instruction after the conversation started. Some providers accept only one system instruction, at the start.` });
    } else {
      conversationStarted = true;
    }
  });

  if (!messages.some((m) => m.role === "user")) errors.push({ code: "no-user-message", severity: "error", message: "There is no user message, so there is no request to answer." });
  else if (messages.at(-1)?.role !== "user" && messages.at(-1)?.role !== "tool") {
    warnings.push({ code: "last-not-user", severity: "warning", message: "The conversation ends with an assistant message. A request usually ends with the turn the model should answer." });
  }
  return [...errors, ...warnings];
}
// #endregion

// #region serialize-request
/** The educational request body: role and content per message, plus toolCallId for tool results. App-only ids are left out. */
export function toRequestBody(messages: readonly ChatMessage[]): { messages: ({ role: MessageRole; content: string } | { role: "tool"; content: string; toolCallId: string })[] } {
  return {
    messages: messages.map((m) => (m.role === "tool" ? { role: m.role, content: m.content, toolCallId: m.toolCallId } : { role: m.role, content: m.content })),
  };
}

/** Pretty-printed JSON with two-space indentation. */
export function serializeRequest(messages: readonly ChatMessage[]): string {
  return JSON.stringify(toRequestBody(messages), null, 2);
}
// #endregion
