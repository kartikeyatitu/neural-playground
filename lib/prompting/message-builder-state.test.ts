import { describe, expect, it } from "vitest";
import { SQL_CONVERSATION } from "../../content/prompt-engineering/conversation";
import { deriveMessageView, initialMessageState, messageBuilderReducer as reduce } from "./message-builder-state";

const ids = (state: ReturnType<typeof initialMessageState>) => state.messages.map((m) => m.id);

describe("Message Builder state", () => {
  it("starts with the lesson's conversation, IDs m1–m4 and history included", () => {
    const state = initialMessageState();
    expect(state.messages.map((m) => [m.role, m.content])).toEqual(SQL_CONVERSATION.map((m) => [m.role, m.content]));
    expect(ids(state)).toEqual(["m1", "m2", "m3", "m4"]);
    expect(state.nextId).toBe(5);
    expect(state.includeHistory).toBe(true);
  });

  it("adds messages with new, never-reused IDs", () => {
    let state = reduce(initialMessageState(), { type: "add", role: "user" });
    expect(ids(state).at(-1)).toBe("m5");
    state = reduce(state, { type: "remove", id: "m5" });
    state = reduce(state, { type: "add", role: "tool" });
    expect(ids(state).at(-1)).toBe("m6");
    expect(state.messages.at(-1)).toMatchObject({ role: "tool", toolCallId: "call_m6", content: "" });
  });

  it("keeps IDs stable through edits, role changes and reordering", () => {
    let state = reduce(initialMessageState(), { type: "edit", id: "m2", content: "No salaries." });
    state = reduce(state, { type: "role", id: "m3", role: "developer" });
    state = reduce(state, { type: "move", id: "m3", direction: -1 });
    expect(ids(state)).toEqual(["m1", "m3", "m2", "m4"]);
    expect(state.messages[2]?.content).toBe("No salaries.");
    expect(state.messages[1]?.role).toBe("developer");
  });

  it("announces moves, including a move that cannot happen", () => {
    expect(reduce(initialMessageState(), { type: "move", id: "m2", direction: 1 }).announcement).toBe("Message 2 moved to position 3 of 4.");
    expect(reduce(initialMessageState(), { type: "move", id: "m1", direction: -1 }).announcement).toBe("Message 1 cannot move further.");
  });

  it("derives the request: with history all four messages, without it the system and the last user message", () => {
    const withHistory = deriveMessageView(initialMessageState());
    expect(withHistory.sent.map((m) => m.id)).toEqual(["m1", "m2", "m3", "m4"]);
    const without = deriveMessageView(reduce(initialMessageState(), { type: "history", include: false }));
    expect(without.sent.map((m) => m.id)).toEqual(["m1", "m4"]);
    expect(without.isSent).toEqual({ m1: true, m2: false, m3: false, m4: true });
    expect(without.json).not.toContain("salaries");
    expect(without.comparison.onlyWithHistory.map((m) => m.id)).toEqual(["m2", "m3"]);
    expect(without.characters).toBeLessThan(withHistory.characters);
  });

  it("validates what is sent: a new empty message is reported", () => {
    const view = deriveMessageView(reduce(initialMessageState(), { type: "add", role: "user" }));
    expect(view.issues).toEqual([expect.objectContaining({ code: "empty-content", messageId: "m5" })]);
  });

  it("reset restores the example and keeps a confirmation for screen readers", () => {
    const changed = reduce(reduce(initialMessageState(), { type: "remove", id: "m1" }), { type: "history", include: false });
    const reset = reduce(changed, { type: "reset" });
    expect({ ...reset, announcement: "" }).toEqual(initialMessageState());
    expect(reset.announcement).toBe("Example conversation restored.");
  });
});

describe("Message Builder edge cases (stabilization review)", () => {
  it("removing every message leaves an empty, invalid request and keeps the counter", () => {
    let state = initialMessageState();
    for (const id of ["m1", "m2", "m3", "m4"]) state = reduce(state, { type: "remove", id });
    expect(state.messages).toEqual([]);
    expect(state.nextId).toBe(5);
    expect(deriveMessageView(state).issues.map((i) => i.code)).toEqual(["no-messages"]);
    expect(reduce(state, { type: "add", role: "user" }).messages.map((m) => m.id)).toEqual(["m5"]);
  });

  it("ignores actions for unknown IDs without changing the messages", () => {
    const state = initialMessageState();
    for (const action of [
      { type: "edit", id: "x", content: "y" },
      { type: "role", id: "x", role: "tool" },
      { type: "remove", id: "x" },
      { type: "move", id: "x", direction: 1 },
      { type: "toolCallId", id: "x", toolCallId: "c" },
    ] as const) expect(reduce(state, action).messages).toEqual(state.messages);
  });

  it("a moved message keeps its edited content and tool call ID", () => {
    let state = reduce(initialMessageState(), { type: "role", id: "m3", role: "tool" });
    state = reduce(state, { type: "toolCallId", id: "m3", toolCallId: "call_42" });
    state = reduce(state, { type: "move", id: "m3", direction: 1 });
    expect(state.messages[3]).toMatchObject({ id: "m3", role: "tool", toolCallId: "call_42" });
  });
});

describe("removal announcements", () => {
  it("say how many messages are left, so repeated removals are announced differently", () => {
    let state = reduce(initialMessageState(), { type: "remove", id: "m1" });
    expect(state.announcement).toBe("Message 1 removed. 3 messages left.");
    state = reduce(state, { type: "remove", id: "m2" });
    state = reduce(state, { type: "remove", id: "m3" });
    expect(state.announcement).toBe("Message 1 removed. 1 message left.");
  });
});
