/**
 * Server-Sent Events, encoded and parsed as plain text. Pure: no network, no timers, no decoding of
 * bytes (callers decode UTF-8 with a streaming TextDecoder first). The server encodes the stream
 * protocol's events with it; the Prompt Studio parses them. Both follow the WHATWG event-stream
 * format: https://html.spec.whatwg.org/multipage/server-sent-events.html#event-stream-interpretation
 */
import type { LlmStreamEvent } from "./contract";

// #region sse-encode
/** One SSE frame. Every line of `data` becomes its own `data:` field, so any text is safe to send. */
export function encodeSseFrame(event: string, data: string): string {
  if (/[\r\n]/.test(event)) throw new Error("An SSE event name cannot contain a line break.");
  const lines = data.split(/\r\n|\r|\n/).map((line) => `data: ${line}\n`);
  return `event: ${event}\n${lines.join("")}\n`;
}

/**
 * A stream-protocol event as one frame: the event name is its type and the data is its JSON. JSON
 * escapes line breaks inside strings, so the data is a single line; encodeSseFrame would still split
 * it correctly if it were not.
 */
export function encodeLlmStreamEvent(event: LlmStreamEvent): string {
  return encodeSseFrame(event.type, JSON.stringify(event));
}
// #endregion

// #region sse-parse
export interface SseMessage {
  /** The `event` field, or "message" when the frame named none. */
  readonly event: string;
  /** The `data` fields joined with line breaks. */
  readonly data: string;
}

export interface SseParser {
  /** Feeds the next piece of decoded text, cut anywhere; returns the messages it completed. */
  push(text: string): SseMessage[];
  /**
   * The input has ended. Returns whether anything was left unfinished: a line without its line break
   * or fields without the blank line that dispatches them. Per the spec, that remainder is discarded.
   */
  end(): { readonly incomplete: boolean };
}

/** Thrown by push() when one message (or one unterminated line) grows past the limit. */
export class SseLimitError extends Error {
  constructor(limit: number) {
    super(`An SSE message exceeded ${limit} characters.`);
    this.name = "SseLimitError";
  }
}

/** Generous for one response: the largest allowed output is far smaller, even as escaped JSON. */
export const DEFAULT_MAX_SSE_MESSAGE_CHARS = 2_000_000;

export function createSseParser(options: { readonly maxMessageChars?: number } = {}): SseParser {
  const limit = options.maxMessageChars ?? DEFAULT_MAX_SSE_MESSAGE_CHARS;
  let buffer = "";
  let started = false;
  // A CR at the very end of a chunk ends a line; an LF at the start of the next chunk belongs to it.
  let skipLeadingLf = false;
  let eventName = "";
  let data: string[] = [];
  let pendingChars = 0;

  const field = (line: string, out: SseMessage[]) => {
    if (line === "") {
      // A blank line dispatches. Without any data field there is nothing to dispatch.
      if (data.length > 0) out.push({ event: eventName === "" ? "message" : eventName, data: data.join("\n") });
      eventName = "";
      data = [];
      pendingChars = 0;
      return;
    }
    if (line.startsWith(":")) return; // A comment, e.g. a keep-alive.
    const colon = line.indexOf(":");
    const name = colon === -1 ? line : line.slice(0, colon);
    let value = colon === -1 ? "" : line.slice(colon + 1);
    if (value.startsWith(" ")) value = value.slice(1);
    pendingChars += value.length;
    if (pendingChars > limit) throw new SseLimitError(limit);
    if (name === "event") eventName = value;
    else if (name === "data") data.push(value);
    // "id" and "retry" are valid but unused here; unknown fields are ignored, as the spec requires.
  };

  return {
    push(text) {
      const out: SseMessage[] = [];
      let chunk = text;
      if (!started && chunk.length > 0) {
        started = true;
        if (chunk.startsWith("﻿")) chunk = chunk.slice(1);
      }
      if (skipLeadingLf && chunk.length > 0) {
        if (chunk.startsWith("\n")) chunk = chunk.slice(1);
        skipLeadingLf = false;
      }
      buffer += chunk;
      let from = 0;
      for (let i = 0; i < buffer.length; i += 1) {
        const ch = buffer.charCodeAt(i);
        if (ch !== 10 && ch !== 13) continue;
        field(buffer.slice(from, i), out);
        if (ch === 13) {
          if (i + 1 < buffer.length) {
            if (buffer.charCodeAt(i + 1) === 10) i += 1;
          } else {
            skipLeadingLf = true;
          }
        }
        from = i + 1;
      }
      buffer = buffer.slice(from);
      if (buffer.length + pendingChars > limit) throw new SseLimitError(limit);
      return out;
    },
    end() {
      const incomplete = buffer.length > 0 || data.length > 0 || eventName !== "";
      buffer = "";
      data = [];
      eventName = "";
      pendingChars = 0;
      return { incomplete };
    },
  };
}
// #endregion
