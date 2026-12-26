import "server-only";

/**
 * Request guards for the model API, written against the Web Request API so they can be tested by
 * constructing `new Request(...)` without a running server.
 */

// #region bounded-body
export type BodyResult =
  | { readonly ok: true; readonly text: string }
  | { readonly ok: false; readonly code: "payload-too-large" | "invalid-request" | "timeout" | "cancelled"; readonly message: string };

export interface BodyLimits {
  /** Upload deadline in milliseconds: a body that has not fully arrived by then is abandoned. */
  readonly timeoutMs?: number;
  /** The request's own signal: the client disconnected or cancelled. */
  readonly signal?: AbortSignal;
}

/**
 * Reads the body as UTF-8 text, consuming at most `maxBytes` bytes from the stream, within the
 * upload deadline. Content-Length is only used to refuse early when it already declares too much; a
 * missing or understated header cannot get more than `maxBytes` read, because the bytes themselves
 * are counted. A slow or stalled body cannot hold the request open: each read races the deadline and
 * the client's signal, and the stream is cancelled when either wins.
 */
export async function readBoundedText(request: Request, maxBytes: number, limits: BodyLimits = {}): Promise<BodyResult> {
  const declared = request.headers.get("content-length");
  if (declared !== null) {
    if (!/^\d{1,15}$/.test(declared.trim())) return { ok: false, code: "invalid-request", message: "The Content-Length header is invalid." };
    if (Number(declared) > maxBytes) return { ok: false, code: "payload-too-large", message: `The request body can be at most ${maxBytes} bytes.` };
  }
  const cancelled: BodyResult = { ok: false, code: "cancelled", message: "The request was cancelled." };
  const late: BodyResult = { ok: false, code: "timeout", message: "The request body did not arrive in time." };
  if (limits.signal?.aborted) return cancelled;
  if (limits.timeoutMs !== undefined && limits.timeoutMs <= 0) return late;
  if (!request.body) return { ok: true, text: "" };

  const reader = request.body.getReader();
  let timer: ReturnType<typeof setTimeout> | undefined;
  let onAbort: (() => void) | undefined;
  // Settles with the reason reading must stop; never rejects.
  const interrupted = new Promise<"timeout" | "cancelled">((resolve) => {
    if (limits.timeoutMs !== undefined) timer = setTimeout(() => resolve("timeout"), limits.timeoutMs);
    onAbort = () => resolve("cancelled");
    limits.signal?.addEventListener("abort", onAbort, { once: true });
  });
  // Stop reading and discard the rest; not awaited, because a stalled source may never confirm.
  const abandon = () => void reader.cancel().catch(() => undefined);
  const chunks: Uint8Array[] = [];
  let total = 0;
  try {
    for (;;) {
      let next: ReadableStreamReadResult<Uint8Array> | "timeout" | "cancelled";
      try {
        next = await Promise.race([reader.read(), interrupted]);
      } catch {
        // The stream itself failed, typically because the client went away mid-upload.
        abandon();
        return limits.signal?.aborted ? cancelled : { ok: false, code: "invalid-request", message: "The request body could not be read." };
      }
      if (next === "timeout" || next === "cancelled") {
        abandon();
        return next === "timeout" ? late : cancelled;
      }
      if (next.done) break;
      total += next.value.byteLength;
      if (total > maxBytes) {
        // Stop reading: the rest of the stream is never buffered.
        abandon();
        return { ok: false, code: "payload-too-large", message: `The request body can be at most ${maxBytes} bytes.` };
      }
      chunks.push(next.value);
    }
  } finally {
    clearTimeout(timer);
    if (onAbort) limits.signal?.removeEventListener("abort", onAbort);
    reader.releaseLock();
  }
  const bytes = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  try {
    return { ok: true, text: new TextDecoder("utf-8", { fatal: true }).decode(bytes) };
  } catch {
    return { ok: false, code: "invalid-request", message: "The request body is not valid UTF-8." };
  }
}

/** JSON.parse without throwing. The parsed value is still untrusted `unknown`. */
export function parseJson(text: string): { readonly ok: true; readonly value: unknown } | { readonly ok: false } {
  try {
    const value: unknown = JSON.parse(text);
    return { ok: true, value };
  } catch {
    return { ok: false };
  }
}
// #endregion

// #region request-guards
/** `application/json`, optionally with `charset=utf-8`; anything else is 415. */
export function isJsonContentType(request: Request): boolean {
  const value = request.headers.get("content-type");
  if (value === null) return false;
  const [type = "", ...params] = value.toLowerCase().split(";").map((p) => p.trim());
  return type === "application/json" && params.every((p) => p === "" || p === "charset=utf-8");
}

/**
 * Cross-site request protection for cookie-authenticated POSTs. Browsers send Origin on every POST
 * and, in current browsers, Sec-Fetch-Site. A request is accepted only when the Origin is the API's
 * own origin (or a configured one) and Sec-Fetch-Site, when present, says "same-origin". This works
 * together with the SameSite=Strict cookie and the JSON-only content type.
 */
export function isSameOrigin(request: Request, allowedOrigins: readonly string[]): boolean {
  const site = request.headers.get("sec-fetch-site");
  if (site !== null && site !== "same-origin") return false;
  const origin = request.headers.get("origin");
  if (origin === null) return false;
  return origin === new URL(request.url).origin || allowedOrigins.includes(origin);
}

/** Whether the client connected over HTTPS, so the session cookie gets the Secure flag. */
export function isSecureRequest(request: Request): boolean {
  return new URL(request.url).protocol === "https:" || request.headers.get("x-forwarded-proto") === "https";
}

/**
 * A key for per-client sign-in limits. On Vercel the platform sets x-forwarded-for; elsewhere it can
 * be spoofed, which is why this only limits sign-in attempts, never authorizes anything.
 */
export function clientKey(request: Request): string {
  const forwarded = request.headers.get("x-forwarded-for")?.split(",")[0]?.trim() ?? "";
  return `ip:${/^[0-9a-fA-F:.]{2,45}$/.test(forwarded) ? forwarded : "unknown"}`;
}
// #endregion
