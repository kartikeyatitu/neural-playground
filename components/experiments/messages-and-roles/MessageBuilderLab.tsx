"use client";

import { useEffect, useId, useReducer, useRef, useState } from "react";
import { CopyButton } from "@/components/implement/shared/CopyButton";
import { ROLE_TONES } from "@/components/prompting/palette";
import { MESSAGE_ROLES, ROLE_LABELS, isMessageRole, messageId, type ChatMessage, type MessageRole } from "@/lib/prompting/messages";
import { deriveMessageView, initialMessageState, messageBuilderReducer, type MessageBuilderAction } from "@/lib/prompting/message-builder-state";

type Dispatch = (action: MessageBuilderAction) => void;
/** Where keyboard focus should go after a change that moves or removes the focused control. */
type FocusTarget = { id: string; control: "up" | "down" | "content" } | { id: null; control: "add" };

const controlKey = (id: string, control: string) => `${id}:${control}`;

// #region message-card
/**
 * One message, rendered from data. Every input is controlled. Move buttons are real buttons with
 * labels that say which message moves and where, so reordering works with a keyboard and a
 * screen reader; there is no drag and drop.
 */
function MessageCard({
  message,
  index,
  count,
  sent,
  dispatch,
  register,
  onMoved,
  onRemoved,
}: {
  message: ChatMessage;
  index: number;
  count: number;
  sent: boolean;
  dispatch: Dispatch;
  register: (key: string, element: HTMLElement | null) => void;
  onMoved: (id: string, direction: -1 | 1) => void;
  onRemoved: (index: number) => void;
}) {
  const baseId = useId();
  const tone = ROLE_TONES[message.role];
  const number = index + 1;
  const buttonClass =
    "rounded-md border border-line px-2 py-1 text-xs text-fg hover:bg-surface focus-visible:outline-2 focus-visible:outline-accent disabled:cursor-not-allowed disabled:opacity-40";

  return (
    <li className={`flex flex-col gap-2 rounded-xl border-l-4 bg-canvas/40 p-3 ${tone.border} ${sent ? "" : "border-dashed"}`}>
      <div className="flex flex-wrap items-center gap-2">
        <span className="font-mono text-xs text-muted">#{number}</span>
        <label htmlFor={`${baseId}-role`} className="sr-only">
          Role of message {number}
        </label>
        <select
          id={`${baseId}-role`}
          value={message.role}
          onChange={(event) => {
            if (isMessageRole(event.target.value)) dispatch({ type: "role", id: message.id, role: event.target.value });
          }}
          className={`rounded-md border border-line bg-canvas px-2 py-1 text-sm font-medium focus-visible:outline-2 focus-visible:outline-accent ${tone.text}`}
        >
          {MESSAGE_ROLES.map((role) => (
            <option key={role} value={role}>
              {ROLE_LABELS[role]}
            </option>
          ))}
        </select>
        {!sent && <span className="rounded-md border border-dashed border-line px-1.5 py-0.5 text-[11px] text-muted">not sent without history</span>}
        <span className="ml-auto flex gap-1">
          <button
            type="button"
            ref={(el) => register(controlKey(message.id, "up"), el)}
            disabled={index === 0}
            onClick={() => onMoved(message.id, -1)}
            aria-label={`Move message ${number} up to position ${number - 1}`}
            className={buttonClass}
          >
            ↑ Up
          </button>
          <button
            type="button"
            ref={(el) => register(controlKey(message.id, "down"), el)}
            disabled={index === count - 1}
            onClick={() => onMoved(message.id, 1)}
            aria-label={`Move message ${number} down to position ${number + 1}`}
            className={buttonClass}
          >
            ↓ Down
          </button>
          <button
            type="button"
            onClick={() => onRemoved(index)}
            aria-label={`Remove message ${number}`}
            className={`${buttonClass} text-rose-300`}
          >
            Remove
          </button>
        </span>
      </div>
      <label htmlFor={`${baseId}-content`} className="sr-only">
        Content of message {number} ({ROLE_LABELS[message.role]})
      </label>
      <textarea
        id={`${baseId}-content`}
        ref={(el) => register(controlKey(message.id, "content"), el)}
        value={message.content}
        onChange={(event) => dispatch({ type: "edit", id: message.id, content: event.target.value })}
        rows={2}
        placeholder={`${ROLE_LABELS[message.role]} message`}
        className="field-sizing-content min-h-16 w-full resize-y rounded-lg border border-line bg-canvas px-3 py-2 text-sm leading-6 text-fg placeholder:text-muted/70 focus-visible:outline-2 focus-visible:outline-accent"
      />
      {message.role === "tool" && (
        <label className="flex flex-wrap items-center gap-2 text-xs text-muted">
          Tool call ID
          <input
            value={message.toolCallId}
            onChange={(event) => dispatch({ type: "toolCallId", id: message.id, toolCallId: event.target.value })}
            className="min-w-0 flex-1 rounded-md border border-line bg-canvas px-2 py-1 font-mono text-xs text-fg focus-visible:outline-2 focus-visible:outline-accent"
          />
        </label>
      )}
    </li>
  );
}
// #endregion

function RequestList({ title, messages, emphasis }: { title: string; messages: readonly ChatMessage[]; emphasis: readonly ChatMessage[] }) {
  return (
    <div className="flex min-w-0 flex-col gap-2">
      <h4 className="text-sm font-medium text-fg">
        {title} <span className="font-mono text-xs font-normal text-muted">· {messages.length} messages</span>
      </h4>
      <ol className="flex flex-col gap-1.5">
        {messages.map((m) => (
          <li key={m.id} className={`flex flex-col gap-0.5 rounded-lg border-l-4 px-3 py-1.5 ${ROLE_TONES[m.role].border} ${ROLE_TONES[m.role].bg}`}>
            <span className={`text-xs font-medium ${ROLE_TONES[m.role].text}`}>
              {ROLE_LABELS[m.role]}
              {emphasis.includes(m) && <span className="ml-2 font-normal text-amber-300">only with history</span>}
            </span>
            <span className="text-sm break-words text-fg">{m.content || <span className="text-muted">(empty)</span>}</span>
          </li>
        ))}
      </ol>
    </div>
  );
}

export function MessageBuilderLab() {
// #region message-use-reducer
  const [state, dispatch] = useReducer(messageBuilderReducer, undefined, initialMessageState);
  const view = deriveMessageView(state); // derived, never stored
// #endregion
  const [newRole, setNewRole] = useState<MessageRole>("user");
  // Where focus goes after the next commit. A ref, not state: setting it must not cause a render.
  const pendingFocus = useRef<FocusTarget | null>(null);
  // A plain object of DOM elements by "id:control"; refs, so updating it never re-renders.
  const controls = useRef<Record<string, HTMLElement | null>>({});
  const addButton = useRef<HTMLButtonElement>(null);
  const historyId = useId();
  const newRoleId = useId();

  const register = (key: string, element: HTMLElement | null) => {
    controls.current[key] = element;
  };

// #region focus-after-move
  // After a move or removal React re-renders the list; this effect (no dependency list, so it runs
  // after every commit) then puts focus back on a sensible control, so keyboard users can press
  // "Up" repeatedly without losing their place. It touches only the DOM, never React state.
  useEffect(() => {
    const target = pendingFocus.current;
    if (!target) return;
    pendingFocus.current = null;
    const element = target.id === null ? addButton.current : controls.current[controlKey(target.id, target.control)];
    if (element instanceof HTMLButtonElement && element.disabled) {
      // At the top or bottom the pressed button is disabled: focus its partner instead.
      controls.current[controlKey(target.id ?? "", target.control === "up" ? "down" : "up")]?.focus();
    } else {
      element?.focus();
    }
  });
// #endregion

  const onMoved = (id: string, direction: -1 | 1) => {
    dispatch({ type: "move", id, direction });
    pendingFocus.current = { id, control: direction === -1 ? "up" : "down" };
  };
  const onRemoved = (index: number) => {
    const message = state.messages[index];
    if (!message) return;
    const neighbour = state.messages[index + 1] ?? state.messages[index - 1];
    dispatch({ type: "remove", id: message.id });
    pendingFocus.current = neighbour ? { id: neighbour.id, control: "content" } : { id: null, control: "add" };
  };

  return (
    <div className="flex flex-col gap-8">
      <p className="sr-only" aria-live="polite">
        {state.announcement}
      </p>

      <section id="builder" aria-labelledby="message-builder-heading" className="flex scroll-mt-24 flex-col gap-4">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div className="flex flex-col gap-1">
            <h3 id="message-builder-heading" className="text-lg font-semibold text-fg">
              Message Builder
            </h3>
            <p className="text-sm text-muted">Messages are sent in this order. Use Up and Down to reorder.</p>
          </div>
          <div className="flex flex-wrap items-center gap-3">
            <label htmlFor={historyId} className="flex cursor-pointer items-center gap-2 rounded-md text-sm text-fg has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-accent">
              <input
                id={historyId}
                type="checkbox"
                checked={state.includeHistory}
                onChange={(event) => dispatch({ type: "history", include: event.target.checked })}
                className="size-4 accent-accent focus-visible:outline-none"
              />
              Include conversation history
            </label>
            <button
              type="button"
              onClick={() => dispatch({ type: "reset" })}
              className="rounded-lg border border-line px-3 py-1.5 text-sm text-fg hover:bg-surface focus-visible:outline-2 focus-visible:outline-accent"
            >
              Reset example
            </button>
          </div>
        </div>

        <div className="grid gap-6 lg:grid-cols-2 lg:items-start">
          <div className="flex flex-col gap-3">
            {state.messages.length === 0 ? (
              <p className="rounded-xl border border-dashed border-line px-4 py-3 text-sm text-muted">No messages. Add one below.</p>
            ) : (
              <ol className="flex flex-col gap-3" aria-label="Conversation messages, in order">
                {state.messages.map((message, index) => (
                  <MessageCard
                    key={message.id}
                    message={message}
                    index={index}
                    count={state.messages.length}
                    sent={view.isSent[message.id] ?? false}
                    dispatch={dispatch}
                    register={register}
                    onMoved={onMoved}
                    onRemoved={onRemoved}
                  />
                ))}
              </ol>
            )}
            <div className="flex flex-wrap items-center gap-2 rounded-xl border border-dashed border-line p-3">
              <label htmlFor={newRoleId} className="text-sm text-muted">
                New message role
              </label>
              <select
                id={newRoleId}
                value={newRole}
                onChange={(event) => {
                  if (isMessageRole(event.target.value)) setNewRole(event.target.value);
                }}
                className="rounded-md border border-line bg-canvas px-2 py-1 text-sm text-fg focus-visible:outline-2 focus-visible:outline-accent"
              >
                {MESSAGE_ROLES.map((role) => (
                  <option key={role} value={role}>
                    {ROLE_LABELS[role]}
                  </option>
                ))}
              </select>
              <button
                ref={addButton}
                type="button"
                onClick={() => {
                  dispatch({ type: "add", role: newRole });
                  pendingFocus.current = { id: messageId(state.nextId), control: "content" };
                }}
                className="rounded-lg border border-line px-3 py-1.5 text-sm font-medium text-fg hover:bg-surface focus-visible:outline-2 focus-visible:outline-accent"
              >
                Add message
              </button>
            </div>
          </div>

          <div className="flex flex-col gap-3 lg:sticky lg:top-20">
            <div className="flex flex-col overflow-hidden rounded-xl border border-line bg-canvas">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line px-3 py-2">
                <h4 className="text-sm font-medium text-fg">Request body (educational JSON)</h4>
                <CopyButton text={view.json} label="Copy JSON" />
              </div>
              <pre tabIndex={0} aria-label="Request body as JSON" className="max-h-96 overflow-auto p-3 font-mono text-[12.5px] leading-5 whitespace-pre-wrap text-fg focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-accent">
                {view.json}
              </pre>
              <p className="border-t border-line px-3 py-2 text-xs text-muted" aria-live="polite">
                {view.sent.length} of {state.messages.length} messages sent · <span className="font-mono text-fg">{view.characters}</span> characters of content (code points, not tokens)
              </p>
            </div>
            <p className="text-xs leading-5 text-muted">
              A provider-neutral teaching format, not a complete request for any provider. A text-only conversation (system, user and assistant messages) happens to match
              the shape of some providers&apos; message arrays, but real requests also need fields such as the model, and providers differ in role names, where system
              instructions go and how tool results are sent (this playground&apos;s <code className="font-mono">toolCallId</code> is not any provider&apos;s field name).
              Nothing is sent anywhere.
            </p>
            {view.issues.length > 0 && (
              <ul className="flex flex-col gap-1.5" aria-label="Request checks">
                {view.issues.map((issue, i) => (
                  <li
                    key={`${issue.code}-${issue.messageId ?? i}`}
                    className={`rounded-lg border-l-2 px-3 py-1.5 text-sm ${issue.severity === "error" ? "border-rose-400 bg-rose-400/5" : "border-amber-400 bg-amber-400/5"}`}
                  >
                    <span className={issue.severity === "error" ? "font-medium text-rose-300" : "font-medium text-amber-300"}>{issue.severity === "error" ? "Error: " : "Warning: "}</span>
                    <span className="text-fg">{issue.message}</span>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
      </section>

      <section id="compare" aria-labelledby="compare-heading" className="flex scroll-mt-24 flex-col gap-4">
        <div className="flex flex-col gap-1">
          <h3 id="compare-heading" className="text-lg font-semibold text-fg">
            With and without conversation history
          </h3>
          <p className="text-sm text-muted">
            Without history, a request keeps the system and developer instructions and only the latest user message. Messages marked “only with history” disappear, and so does
            anything they said.
          </p>
        </div>
        <div className="grid gap-4 md:grid-cols-2">
          <RequestList title="With history" messages={view.comparison.withHistory} emphasis={view.comparison.onlyWithHistory} />
          <RequestList title="Without history" messages={view.comparison.withoutHistory} emphasis={[]} />
        </div>
        <p className="rounded-xl border border-line bg-canvas/40 px-4 py-3 text-sm leading-6 text-muted">
          In the example, the instruction “Do not include employee salaries” is an earlier user message, so it is sent only with history. The assistant&apos;s “Understood” is lost with it,
          and would not have enforced anything anyway: excluding salaries reliably takes application controls such as column permissions.
        </p>
      </section>
    </div>
  );
}
