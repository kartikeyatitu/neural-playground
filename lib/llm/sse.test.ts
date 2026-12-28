import { describe, expect, it } from "vitest";
import type { LlmStreamEvent } from "./contract";
import { createSseParser, encodeLlmStreamEvent, encodeSseFrame, SseLimitError, type SseMessage } from "./sse";

/** Feeds `text` cut at the given positions and returns everything parsed, plus the end state. */
function parseInPieces(text: string, cuts: readonly number[]): { messages: SseMessage[]; incomplete: boolean } {
  const parser = createSseParser();
  const messages: SseMessage[] = [];
  let from = 0;
  for (const cut of [...cuts, text.length]) {
    messages.push(...parser.push(text.slice(from, cut)));
    from = cut;
  }
  return { messages, incomplete: parser.end().incomplete };
}

const RESPONSE = { model: "claude-haiku-5-5", text: "SELECT 1;\nGO", stopReason: "end" as const, usage: { inputTokens: 85, outputTokens: 27, cacheReadInputTokens: null, cacheWriteInputTokens: null }, timing: { totalMs: 605, timeToFirstTextMs: 210 }, providerRequestId: "req_1" };
const EVENTS: LlmStreamEvent[] = [
  { type: "start", model: "claude-haiku-5-5", requestId: "r-1" },
  { type: "delta", text: "SELECT 1;\n" },
  { type: "delta", text: "GO" },
  { type: "done", response: RESPONSE },
];

// #region tests-sse
describe("SSE encoding", () => {
  it("writes one frame per event, with the event name and one data line per line of data", () => {
    expect(encodeSseFrame("delta", "a\nb\r\nc")).toBe("event: delta\ndata: a\ndata: b\ndata: c\n\n");
    expect(encodeLlmStreamEvent({ type: "delta", text: "line 1\nline 2" })).toBe('event: delta\ndata: {"type":"delta","text":"line 1\\nline 2"}\n\n');
    expect(() => encodeSseFrame("bad\nname", "x")).toThrow();
  });
});

describe("SSE parsing", () => {
  const stream = EVENTS.map(encodeLlmStreamEvent).join("");
  const expected = EVENTS.map((e) => ({ event: e.type, data: JSON.stringify(e) }));

  it("parses the encoder's output back into the same events", () => {
    expect(parseInPieces(stream, [])).toEqual({ messages: expected, incomplete: false });
  });

  it("gives the same result however the text is cut, including one character at a time", () => {
    for (let cut = 1; cut < stream.length; cut += 1) expect(parseInPieces(stream, [cut]).messages, `cut at ${cut}`).toEqual(expected);
    expect(parseInPieces(stream, Array.from({ length: stream.length - 1 }, (_, i) => i + 1)).messages).toEqual(expected);
  });

  it("accepts LF, CRLF and CR line endings, including a CRLF split across two pieces", () => {
    const frame = "event: delta\r\ndata: one\r\ndata: two\r\n\r\n";
    for (const text of [frame, frame.replaceAll("\r\n", "\n"), frame.replaceAll("\r\n", "\r")]) expect(parseInPieces(text, []).messages).toEqual([{ event: "delta", data: "one\ntwo" }]);
    // The CR ends one piece and its LF starts the next: still one line break, not a blank line.
    expect(parseInPieces("data: a\r\ndata: b\r\n\r\n", [8, 18]).messages).toEqual([{ event: "message", data: "a\nb" }]);
    // A lone LF piece right after a CR is that CR's LF; the next LF is a real blank line.
    expect(parseInPieces("data: a\r\n\n", [8, 9]).messages).toEqual([{ event: "message", data: "a" }]);
  });

  it("follows the field rules: comments, one optional space, no-colon fields, unknown fields, BOM", () => {
    const text = "﻿: keep-alive\nevent:delta\ndata:no space\ndata:  two spaces\nid: 7\nretry: 1000\nunknown: x\ndata\n\n";
    expect(parseInPieces(text, []).messages).toEqual([{ event: "delta", data: "no space\n two spaces\n" }]);
  });

  it("dispatches nothing for frames without data, and names data-only frames 'message'", () => {
    expect(parseInPieces("event: lonely\n\ndata: x\n\n", []).messages).toEqual([{ event: "message", data: "x" }]);
  });

  it("reports an unfinished frame at the end and discards it", () => {
    expect(parseInPieces("data: complete\n\ndata: cut off", [])).toEqual({ messages: [{ event: "message", data: "complete" }], incomplete: true });
    expect(parseInPieces("data: no blank line\n", []).incomplete).toBe(true);
    expect(parseInPieces("", []).incomplete).toBe(false);
  });

  it("keeps Unicode intact, including astral characters split between pieces", () => {
    const text = encodeSseFrame("delta", "naïve 😀 ✓");
    const index = text.indexOf("😀") + 1; // between the two UTF-16 halves
    expect(parseInPieces(text, [index]).messages).toEqual([{ event: "delta", data: "naïve 😀 ✓" }]);
  });

  it("refuses a message or an unterminated line larger than the limit", () => {
    const parser = createSseParser({ maxMessageChars: 10 });
    expect(() => parser.push("data: 01234567890\n")).toThrow(SseLimitError);
    const lines = createSseParser({ maxMessageChars: 10 });
    expect(() => lines.push("data: 012345678901234")).toThrow(SseLimitError);
    const spread = createSseParser({ maxMessageChars: 10 });
    spread.push("data: 01234\n");
    expect(() => spread.push("data: 56789x\n")).toThrow(SseLimitError);
  });
});
// #endregion
