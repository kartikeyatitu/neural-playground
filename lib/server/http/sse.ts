import "server-only";

/**
 * The SSE response for a streaming generation. Built on the Web Streams API: a pull-based
 * ReadableStream, so the next event is produced only when the consumer (the platform writing to the
 * socket) asks for it. Nothing is buffered ahead of the reader, and a slow client slows the provider
 * read instead of filling memory.
 */
import type { LlmStreamEvent } from "../../llm/contract";
import { encodeLlmStreamEvent } from "../../llm/sse";

// #region sse-response
export const SSE_HEADERS = {
  "Content-Type": "text/event-stream; charset=utf-8",
  // no-transform: proxies must not compress or rewrite (and so buffer) the event stream.
  "Cache-Control": "no-store, no-transform",
  "X-Content-Type-Options": "nosniff",
  // Reverse proxies such as nginx buffer responses unless told not to (Next.js streaming guide).
  "X-Accel-Buffering": "no",
} as const;

export interface StreamSource {
  /** The next event, or null when the stream is complete. Must not reject. */
  next(): Promise<LlmStreamEvent | null>;
  /** The consumer went away (the client disconnected or cancelled the read). */
  cancel(): void;
}

export function sseResponse(source: StreamSource, requestId: string): Response {
  const encoder = new TextEncoder();
  let cancelled = false;
  const body = new ReadableStream<Uint8Array>(
    {
      async pull(controller) {
        const event = await source.next();
        if (cancelled) return;
        if (event === null) {
          controller.close();
          return;
        }
        controller.enqueue(encoder.encode(encodeLlmStreamEvent(event)));
      },
      cancel() {
        cancelled = true;
        source.cancel();
      },
    },
    // High-water mark 0: pull() runs only while a read is waiting, so no event is produced early.
    { highWaterMark: 0 },
  );
  return new Response(body, { status: 200, headers: { ...SSE_HEADERS, "X-Request-Id": requestId } });
}
// #endregion
