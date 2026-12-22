/**
 * State of the Message Builder: a pure reducer, a derived view and screen-reader announcements.
 * No React here, so every transition is unit-tested. Message IDs come from a counter in state, so
 * they never change when messages are edited or reordered and never repeat after a removal.
 */
import { SQL_CONVERSATION } from "../../content/prompt-engineering/conversation";
import {
  ROLE_LABELS,
  changeRole,
  contentCharacters,
  createMessage,
  editContent,
  messageId,
  moveMessage,
  removeMessage,
  requestMessages,
  serializeRequest,
  setToolCallId,
  validateMessages,
  type ChatMessage,
  type MessageIssue,
  type MessageRole,
} from "./messages";

// #region message-builder-state
export interface MessageBuilderState {
  messages: readonly ChatMessage[];
  /** The next ID number. Only ever increases, so IDs stay unique and stable. */
  nextId: number;
  includeHistory: boolean;
  /** The last change, in words, for a polite live region (reordering is otherwise silent). */
  announcement: string;
}

export type MessageBuilderAction =
  | { type: "add"; role: MessageRole }
  | { type: "edit"; id: string; content: string }
  | { type: "role"; id: string; role: MessageRole }
  | { type: "toolCallId"; id: string; toolCallId: string }
  | { type: "remove"; id: string }
  | { type: "move"; id: string; direction: -1 | 1 }
  | { type: "history"; include: boolean }
  | { type: "reset" };

export function initialMessageState(): MessageBuilderState {
  const messages = SQL_CONVERSATION.map((m, i) => createMessage(messageId(i + 1), m.role, m.content));
  return { messages, nextId: messages.length + 1, includeHistory: true, announcement: "" };
}

const position = (messages: readonly ChatMessage[], id: string) => messages.findIndex((m) => m.id === id) + 1;

export function messageBuilderReducer(state: MessageBuilderState, action: MessageBuilderAction): MessageBuilderState {
  switch (action.type) {
    case "add": {
      const messages = [...state.messages, createMessage(messageId(state.nextId), action.role)];
      return { ...state, messages, nextId: state.nextId + 1, announcement: `${ROLE_LABELS[action.role]} message added as message ${messages.length}.` };
    }
    case "edit":
      return { ...state, messages: editContent(state.messages, action.id, action.content), announcement: "" };
    case "role":
      return { ...state, messages: changeRole(state.messages, action.id, action.role), announcement: `Message ${position(state.messages, action.id)} is now ${ROLE_LABELS[action.role]}.` };
    case "toolCallId":
      return { ...state, messages: setToolCallId(state.messages, action.id, action.toolCallId), announcement: "" };
    case "remove": {
      const messages = removeMessage(state.messages, action.id);
      // The count makes consecutive announcements differ, so screen readers read each one.
      return { ...state, messages, announcement: `Message ${position(state.messages, action.id)} removed. ${messages.length} ${messages.length === 1 ? "message" : "messages"} left.` };
    }
    case "move": {
      const messages = moveMessage(state.messages, action.id, action.direction);
      const from = position(state.messages, action.id);
      const to = position(messages, action.id);
      return { ...state, messages, announcement: from === to ? `Message ${from} cannot move further.` : `Message ${from} moved to position ${to} of ${messages.length}.` };
    }
    case "history":
      return { ...state, includeHistory: action.include, announcement: action.include ? "Conversation history included." : "Conversation history excluded." };
    case "reset":
      return { ...initialMessageState(), announcement: "Example conversation restored." };
  }
}
// #endregion

// #region message-builder-view
export interface MessageBuilderView {
  /** What the request would contain. */
  sent: ChatMessage[];
  /** For each message in the editor: is it in the request? */
  isSent: Readonly<Record<string, boolean>>;
  json: string;
  issues: MessageIssue[];
  characters: number;
  /** The same conversation with and without history, for the comparison. */
  comparison: { withHistory: ChatMessage[]; withoutHistory: ChatMessage[]; onlyWithHistory: ChatMessage[] };
}

export function deriveMessageView(state: MessageBuilderState): MessageBuilderView {
  const sent = requestMessages(state.messages, state.includeHistory);
  const withHistory = requestMessages(state.messages, true);
  const withoutHistory = requestMessages(state.messages, false);
  return {
    sent,
    isSent: Object.fromEntries(state.messages.map((m) => [m.id, sent.includes(m)])),
    json: serializeRequest(sent),
    issues: validateMessages(sent),
    characters: contentCharacters(sent),
    comparison: { withHistory, withoutHistory, onlyWithHistory: withHistory.filter((m) => !withoutHistory.includes(m)) },
  };
}
// #endregion
