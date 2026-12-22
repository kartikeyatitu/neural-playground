import { describe, expect, it } from "vitest";
import {
  changeRole,
  contentCharacters,
  createMessage,
  editContent,
  isMessageRole,
  messageId,
  moveMessage,
  removeMessage,
  requestMessages,
  serializeRequest,
  setToolCallId,
  toRequestBody,
  validateMessages,
  type ChatMessage,
} from "./messages";

const conversation: readonly ChatMessage[] = [
  createMessage("m1", "system", "You are a PostgreSQL expert. Generate only read-only SQL."),
  createMessage("m2", "user", "Do not include employee salaries."),
  createMessage("m3", "assistant", "Understood. I will exclude salary information."),
  createMessage("m4", "user", "Schema: employees(id, name, department, salary). Task: Retrieve employees in Engineering."),
];
const ids = (messages: readonly ChatMessage[]) => messages.map((m) => m.id);

describe("creating messages", () => {
  it("creates text and tool messages; a tool message gets a call ID", () => {
    expect(createMessage("m7", "user", "hi")).toEqual({ id: "m7", role: "user", content: "hi" });
    expect(createMessage("m8", "tool")).toEqual({ id: "m8", role: "tool", content: "", toolCallId: "call_m8" });
  });

  it("derives IDs from a counter, so they are deterministic", () => {
    expect(messageId(1)).toBe("m1");
    expect(messageId(12)).toBe("m12");
  });

  it("recognises only the supported roles", () => {
    expect(["system", "developer", "user", "assistant", "tool"].every(isMessageRole)).toBe(true);
    expect(isMessageRole("model")).toBe(false);
    expect(isMessageRole("toString")).toBe(false);
  });
});

// #region tests-immutable-updates
describe("immutable updates", () => {
  it("edits one message's content and returns a new array", () => {
    const edited = editContent(conversation, "m2", "Never show salaries.");
    expect(edited[1]?.content).toBe("Never show salaries.");
    expect(conversation[1]?.content).toBe("Do not include employee salaries.");
    expect(edited).not.toBe(conversation);
    expect(edited[0]).toBe(conversation[0]); // untouched messages are reused, not copied
  });

  it("changes role, adding and removing the tool call ID", () => {
    const asTool = changeRole(conversation, "m3", "tool");
    expect(asTool[2]).toEqual({ id: "m3", role: "tool", content: conversation[2]?.content, toolCallId: "call_m3" });
    const back = changeRole(asTool, "m3", "assistant");
    expect(back[2]).toEqual(conversation[2]);
    expect(Object.hasOwn(back[2] ?? {}, "toolCallId")).toBe(false);
    expect(changeRole(conversation, "m1", "system")[0]).toBe(conversation[0]);
  });

  it("sets a tool call ID only on tool messages", () => {
    const withTool = [...conversation, createMessage("m5", "tool", "3 rows")];
    expect(setToolCallId(withTool, "m5", "call_abc")[4]).toMatchObject({ toolCallId: "call_abc" });
    expect(setToolCallId(withTool, "m2", "call_abc")[1]).toBe(withTool[1]);
  });

  it("removes a message by ID and keeps the others' IDs", () => {
    expect(ids(removeMessage(conversation, "m3"))).toEqual(["m1", "m2", "m4"]);
    expect(ids(removeMessage(conversation, "missing"))).toEqual(["m1", "m2", "m3", "m4"]);
  });

  it("moves a message up or down by one, and ignores moves past either end", () => {
    expect(ids(moveMessage(conversation, "m3", -1))).toEqual(["m1", "m3", "m2", "m4"]);
    expect(ids(moveMessage(conversation, "m3", 1))).toEqual(["m1", "m2", "m4", "m3"]);
    expect(ids(moveMessage(conversation, "m1", -1))).toEqual(["m1", "m2", "m3", "m4"]);
    expect(ids(moveMessage(conversation, "m4", 1))).toEqual(["m1", "m2", "m3", "m4"]);
    expect(ids(moveMessage(conversation, "nope", 1))).toEqual(["m1", "m2", "m3", "m4"]);
    expect(ids(conversation)).toEqual(["m1", "m2", "m3", "m4"]);
  });
});
// #endregion


describe("requestMessages", () => {
  it("sends every message with history", () => {
    expect(ids(requestMessages(conversation, true))).toEqual(["m1", "m2", "m3", "m4"]);
  });

  it("without history, keeps instructions and the latest user message only, so the salary instruction is not sent", () => {
    const sent = requestMessages(conversation, false);
    expect(ids(sent)).toEqual(["m1", "m4"]);
    expect(sent.some((m) => m.content.includes("salaries"))).toBe(false);
  });

  it("counts content characters as code points", () => {
    expect(contentCharacters([createMessage("a", "user", "café 🙂")])).toBe(6);
    expect(contentCharacters(requestMessages(conversation, true))).toBeGreaterThan(contentCharacters(requestMessages(conversation, false)));
  });
});

describe("validateMessages", () => {
  it("accepts the lesson's conversation", () => {
    expect(validateMessages(conversation)).toEqual([]);
  });

  it("requires at least one message, non-empty content and a user message", () => {
    expect(validateMessages([]).map((i) => i.code)).toEqual(["no-messages"]);
    expect(validateMessages([createMessage("a", "system", "S")]).map((i) => i.code)).toEqual(["no-user-message"]);
    expect(validateMessages([createMessage("a", "user", "  ")])).toEqual([expect.objectContaining({ code: "empty-content", messageId: "a", severity: "error" })]);
  });

  it("checks tool results: a call ID is required, and a result should follow an assistant turn", () => {
    const orphan = [createMessage("a", "user", "Q"), { ...createMessage("b", "tool", "3 rows"), toolCallId: "" }];
    expect(validateMessages(orphan).map((i) => i.code)).toEqual(["missing-tool-call-id", "orphan-tool-result"]);
    const ok = [createMessage("a", "user", "Q"), createMessage("b", "assistant", "calling"), createMessage("c", "tool", "3 rows")];
    expect(validateMessages(ok)).toEqual([]);
  });

  it("warns about instructions after the conversation starts, and about ending on an assistant turn", () => {
    const late = [createMessage("a", "user", "Q"), createMessage("b", "developer", "Be brief"), createMessage("c", "assistant", "A")];
    expect(validateMessages(late).map((i) => [i.code, i.severity])).toEqual([
      ["late-instruction", "warning"],
      ["last-not-user", "warning"],
    ]);
  });
});

describe("serialisation", () => {
  it("leaves out app-only IDs and keeps role order", () => {
    const body = toRequestBody(conversation);
    expect(body.messages.map((m) => m.role)).toEqual(["system", "user", "assistant", "user"]);
    expect(serializeRequest(conversation)).not.toContain('"id"');
  });

  it("writes toolCallId only for tool messages, as two-space indented JSON that round-trips", () => {
    const json = serializeRequest([createMessage("a", "tool", "3 rows")]);
    expect(json).toBe('{\n  "messages": [\n    {\n      "role": "tool",\n      "content": "3 rows",\n      "toolCallId": "call_a"\n    }\n  ]\n}');
    expect(JSON.parse(serializeRequest(conversation))).toEqual(toRequestBody(conversation));
  });
});

describe("edge cases (stabilization review)", () => {
  const sys = (id: string, c = "S") => createMessage(id, "system", c);
  const dev = (id: string, c = "D") => createMessage(id, "developer", c);
  const user = (id: string, c = "U") => createMessage(id, "user", c);
  const asst = (id: string, c = "A") => createMessage(id, "assistant", c);
  const tool = (id: string, callId: string, c = "R") => ({ ...createMessage(id, "tool", c), toolCallId: callId });

  it("handles an empty conversation everywhere", () => {
    expect(requestMessages([], true)).toEqual([]);
    expect(requestMessages([], false)).toEqual([]);
    expect(serializeRequest([])).toBe('{\n  "messages": []\n}');
    expect(contentCharacters([])).toBe(0);
  });

  it("without history and without a user message, sends only the instructions", () => {
    expect(ids(requestMessages([sys("a"), asst("b"), dev("c")], false))).toEqual(["a", "c"]);
  });

  it("keeps every system and developer message, in order, including late ones, and warns only about the late one", () => {
    const list = [sys("a"), dev("b"), user("c"), dev("d"), user("e")];
    expect(ids(requestMessages(list, false))).toEqual(["a", "b", "d", "e"]);
    expect(validateMessages(list).map((i) => [i.code, i.messageId])).toEqual([["late-instruction", "d"]]);
  });

  it("drops a trailing tool result without history (teaching definition), and keeps it with history", () => {
    const list = [user("a"), asst("b", "calling"), tool("c", "call_1")];
    expect(ids(requestMessages(list, false))).toEqual(["a"]);
    expect(ids(requestMessages(list, true))).toEqual(["a", "b", "c"]);
  });

  it("flags disconnected tool results: no preceding assistant turn, a blank call ID, a repeated call ID", () => {
    const list = [user("a"), tool("b", "call_1"), asst("c"), tool("d", "call_2"), tool("e", "call_2"), tool("f", " ")];
    expect(validateMessages(list).map((i) => [i.code, i.messageId])).toEqual([
      ["missing-tool-call-id", "f"],
      ["orphan-tool-result", "b"],
      ["duplicate-tool-call-id", "e"],
    ]);
  });

  it("accepts parallel tool results with distinct call IDs after one assistant turn", () => {
    expect(validateMessages([user("a"), asst("b"), tool("c", "call_1"), tool("d", "call_2")])).toEqual([]);
  });

  it("treats whitespace-only content as empty, but keeps it verbatim in the JSON", () => {
    expect(validateMessages([user("a", " \n ")]).map((i) => i.code)).toEqual(["empty-content"]);
    expect(JSON.parse(serializeRequest([user("a", " \n ")]))).toEqual({ messages: [{ role: "user", content: " \n " }] });
  });
});
