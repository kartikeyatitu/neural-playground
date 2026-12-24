"use client";

import { useId } from "react";
import { useFocusAfterChange } from "@/components/experiments/prompting-techniques/ui";
import { ROLE_TONES } from "@/components/prompting/palette";
import type { LlmFieldError, LlmRole } from "@/lib/llm/contract";
import { ROLE_NAMES, type StudioAction, type StudioState } from "@/lib/studio/studio-state";
import { itemButtonClass, primaryButtonClass, secondaryButtonClass, StudioPanel } from "./ui";

type Dispatch = (action: StudioAction) => void;

const textareaClass =
  "field-sizing-content min-h-24 w-full resize-y rounded-lg border border-line bg-canvas px-3 py-2 text-sm leading-6 text-fg placeholder:text-muted/70 focus-visible:outline-2 focus-visible:outline-accent aria-[invalid=true]:border-rose-400";

function FieldError({ id, errors }: { id: string; errors: readonly LlmFieldError[] }) {
  if (errors.length === 0) return null;
  return (
    <p id={id} className="text-xs text-rose-300">
      {errors.map((e) => e.message).join(" ")}
    </p>
  );
}

/**
 * The SYSTEM card and the conversation. The system message is the request's separate `system` field
 * in the provider-neutral contract, so it stays first and has no Move controls; the other cards are
 * the `messages` list, reorderable with buttons (no drag and drop), with focus kept on the control.
 */
export function MessageEditor({ state, errors, dispatch, onRun, onReset, onCancel, running, headingId }: { state: StudioState; errors: readonly LlmFieldError[]; dispatch: Dispatch; onRun: () => void; onReset: () => void; onCancel: () => void; running: boolean; headingId: string }) {
  const focus = useFocusAfterChange();
  const baseId = useId();
  const errorsAt = (prefix: string) => errors.filter((e) => e.path === prefix || e.path.startsWith(`${prefix}.`));
  const systemErrors = errorsAt("system");

  const move = (id: string, direction: -1 | 1) => {
    focus.request(`${id}:${direction === -1 ? "up" : "down"}`, `${id}:${direction === -1 ? "down" : "up"}`);
    dispatch({ type: "move", id, direction });
  };
  const remove = (index: number) => {
    const message = state.messages[index];
    if (!message) return;
    const neighbour = state.messages[index + 1] ?? state.messages[index - 1];
    focus.request(neighbour ? `${neighbour.id}:content` : "add");
    dispatch({ type: "remove", id: message.id });
  };

  return (
    <StudioPanel title="Messages" description="Edit the instructions and input sent to the model." headingId={headingId}>
      {state.system === null ? (
        <button
          type="button"
          ref={focus.register("add-system")}
          onClick={() => {
            focus.request("system");
            dispatch({ type: "addSystem" });
          }}
          className={secondaryButtonClass}
        >
          + Add system message
        </button>
      ) : (
        <div className={`flex flex-col gap-2 rounded-xl border border-line bg-canvas/60 p-3 ${systemErrors.length ? "border-rose-400/60" : ""}`}>
          <div className="flex items-center gap-2">
            <span className={`font-mono text-xs font-semibold ${ROLE_TONES.system.text}`}>SYSTEM</span>
            <span className="text-[11px] text-muted">sent as the request&apos;s system field</span>
            <button
              type="button"
              onClick={() => {
                focus.request("add-system");
                dispatch({ type: "removeSystem" });
              }}
              aria-label="Remove the system message"
              className={`${itemButtonClass} ml-auto hover:text-rose-300`}
            >
              Remove
            </button>
          </div>
          <label htmlFor={`${baseId}-system`} className="sr-only">
            System message
          </label>
          <textarea
            id={`${baseId}-system`}
            ref={focus.register("system")}
            value={state.system}
            onChange={(e) => dispatch({ type: "system", content: e.target.value })}
            placeholder="Optional instructions for the model"
            aria-invalid={systemErrors.length > 0}
            aria-describedby={systemErrors.length ? `${baseId}-system-error` : undefined}
            className={textareaClass}
          />
          <FieldError id={`${baseId}-system-error`} errors={systemErrors} />
        </div>
      )}

      <ol className="flex flex-col gap-3" aria-label="Conversation messages">
        {state.messages.map((message, index) => {
          const n = index + 1;
          const fieldErrors = errorsAt(`messages[${index}]`);
          const errorId = `${baseId}-${message.id}-error`;
          return (
            <li key={message.id} className={`flex flex-col gap-2 rounded-xl border bg-canvas/60 p-3 ${fieldErrors.length ? "border-rose-400/60" : "border-line"}`}>
              <div className="flex flex-wrap items-center gap-1">
                <label htmlFor={`${baseId}-${message.id}-role`} className="sr-only">
                  Role of message {n}
                </label>
                <select
                  id={`${baseId}-${message.id}-role`}
                  value={message.role}
                  onChange={(e) => {
                    const role: LlmRole = e.target.value === "assistant" ? "assistant" : "user";
                    dispatch({ type: "role", id: message.id, role });
                  }}
                  className={`min-h-10 rounded-md border border-line bg-canvas px-2 font-mono text-xs font-semibold uppercase focus-visible:outline-2 focus-visible:outline-accent ${ROLE_TONES[message.role].text}`}
                >
                  <option value="user">User</option>
                  <option value="assistant">Assistant</option>
                </select>
                <span className="ml-auto flex">
                  <button type="button" ref={focus.register(`${message.id}:up`)} disabled={index === 0} onClick={() => move(message.id, -1)} aria-label={`Move message ${n} up to position ${n - 1}`} className={itemButtonClass}>
                    Move ↑
                  </button>
                  <button
                    type="button"
                    ref={focus.register(`${message.id}:down`)}
                    disabled={index === state.messages.length - 1}
                    onClick={() => move(message.id, 1)}
                    aria-label={`Move message ${n} down to position ${n + 1}`}
                    className={itemButtonClass}
                  >
                    ↓
                  </button>
                  <button type="button" onClick={() => remove(index)} aria-label={`Remove message ${n}`} className={`${itemButtonClass} hover:text-rose-300`}>
                    Remove
                  </button>
                </span>
              </div>
              <label htmlFor={`${baseId}-${message.id}`} className="sr-only">
                Content of message {n} ({ROLE_NAMES[message.role]})
              </label>
              <textarea
                id={`${baseId}-${message.id}`}
                ref={focus.register(`${message.id}:content`)}
                value={message.content}
                onChange={(e) => dispatch({ type: "edit", id: message.id, content: e.target.value })}
                placeholder={`${ROLE_NAMES[message.role]} message`}
                aria-invalid={fieldErrors.length > 0}
                aria-describedby={fieldErrors.length ? errorId : undefined}
                className={textareaClass}
              />
              <FieldError id={errorId} errors={fieldErrors} />
            </li>
          );
        })}
      </ol>
      {state.messages.length === 0 && <p className="text-sm text-muted">No messages yet. Add a user message to describe the task.</p>}

      <button
        type="button"
        ref={focus.register("add")}
        onClick={() => {
          focus.request(`m${state.nextId}:content`);
          dispatch({ type: "add" });
        }}
        className={secondaryButtonClass}
      >
        + Add message
      </button>
      <div className="grid grid-cols-[minmax(0,1.85fr)_minmax(0,1fr)] gap-2">
        {/* Submitting: Run is disabled and Cancel replaces Reset, as the design's Submitting state specifies. */}
        <button type="button" onClick={onRun} disabled={running} aria-disabled={running} className={primaryButtonClass}>
          {running ? "Running…" : "Run prompt"}
        </button>
        {running ? (
          <button type="button" onClick={onCancel} className={secondaryButtonClass}>
            Cancel
          </button>
        ) : (
          <button type="button" onClick={onReset} className={secondaryButtonClass}>
            Reset
          </button>
        )}
      </div>
    </StudioPanel>
  );
}
