import "server-only";

/**
 * Access codes and signed sessions for the private playground. Platform cryptography only
 * (node:crypto: SHA-256, HMAC-SHA256, timingSafeEqual); nothing here invents a primitive.
 *
 * A session is a signed statement "code <id> signed in at <iat>, valid until <exp>, signed with key
 * <kid>". It is signed (tamper-evident), not encrypted: it holds no secret, only ids and times.
 * Every protected request verifies it again and re-checks revocation against current configuration.
 */
import { createHash, createHmac, timingSafeEqual } from "node:crypto";
import type { ServerConfig } from "../config/env";

// #region access-code
/** Submitted codes outside this length are rejected before hashing. */
export const ACCESS_CODE_LENGTH = { min: 16, max: 128 } as const;

/**
 * The id of the configured code that matches, or null. Every configured code is compared (no early
 * exit) with timingSafeEqual on fixed-length SHA-256 digests, so timing does not reveal which code
 * or how much of it matched. Expired codes never match.
 */
export function matchAccessCode(submitted: string, config: ServerConfig, nowSeconds: number): string | null {
  if (submitted.length < ACCESS_CODE_LENGTH.min || submitted.length > ACCESS_CODE_LENGTH.max) return null;
  const digest = createHash("sha256").update(submitted, "utf8").digest();
  let match: string | null = null;
  for (const code of config.accessCodes) {
    const equal = timingSafeEqual(digest, code.hash);
    const live = code.expiresAt === null || nowSeconds < code.expiresAt;
    if (equal && live && match === null) match = code.id;
  }
  return match;
}
// #endregion

// #region session-token
export const SESSION_COOKIE = "np_llm_session";
/** The cookie is sent only to the model API, never to pages. */
export const SESSION_COOKIE_PATH = "/api/llm";

export interface Session {
  readonly codeId: string;
  readonly issuedAt: number;
  readonly expiresAt: number;
}

export type SessionCheck = { readonly ok: true; readonly session: Session } | { readonly ok: false; readonly reason: "missing" | "malformed" | "unknown-key" | "bad-signature" | "expired" | "revoked" };

const sign = (secret: Buffer, payload: string) => createHmac("sha256", secret).update(payload, "utf8").digest("base64url");

/** `v1.<codeId>.<iat>.<exp>.<kid>.<hmac>`, signed with the first (newest) configured key. */
export function createSessionToken(codeId: string, nowSeconds: number, config: ServerConfig): string {
  const key = config.sessionKeys[0];
  if (!key) throw new Error("No signing key configured.");
  const payload = `v1.${codeId}.${nowSeconds}.${nowSeconds + config.sessionTtlSeconds}.${key.id}`;
  return `${payload}.${sign(key.secret, payload)}`;
}

/**
 * Verifies a token against the current configuration: format, known key, signature (constant-time),
 * expiry, the valid-after time, and that its code still exists and is not revoked or expired.
 * Removing a key from LLM_SESSION_KEYS therefore revokes every session it signed.
 */
export function verifySessionToken(token: string | null, config: ServerConfig, nowSeconds: number): SessionCheck {
  if (token === null || token === "") return { ok: false, reason: "missing" };
  if (token.length > 256) return { ok: false, reason: "malformed" };
  const parts = token.split(".");
  if (parts.length !== 6) return { ok: false, reason: "malformed" };
  const [version, codeId = "", iatRaw = "", expRaw = "", kid = "", signature = ""] = parts;
  if (version !== "v1" || !/^\d{1,12}$/.test(iatRaw) || !/^\d{1,12}$/.test(expRaw) || !/^[A-Za-z0-9_-]{43}$/.test(signature)) return { ok: false, reason: "malformed" };
  const key = config.sessionKeys.find((k) => k.id === kid);
  if (!key) return { ok: false, reason: "unknown-key" };
  // Compare the canonical text, not decoded bytes: the last base64url character of a 32-byte HMAC has
  // two unused bits, so decoding would accept four spellings of one signature. Both are 43 characters.
  const expected = Buffer.from(sign(key.secret, parts.slice(0, 5).join(".")), "utf8");
  const given = Buffer.from(signature, "utf8");
  if (expected.length !== given.length || !timingSafeEqual(expected, given)) return { ok: false, reason: "bad-signature" };
  const issuedAt = Number(iatRaw);
  const expiresAt = Number(expRaw);
  if (nowSeconds >= expiresAt || expiresAt - issuedAt > config.sessionTtlSeconds) return { ok: false, reason: "expired" };
  const code = config.accessCodes.find((c) => c.id === codeId);
  if (!code || config.revokedCodeIds.includes(codeId) || issuedAt < config.sessionsValidAfter || (code.expiresAt !== null && nowSeconds >= code.expiresAt)) return { ok: false, reason: "revoked" };
  return { ok: true, session: { codeId, issuedAt, expiresAt } };
}
// #endregion

// #region session-cookie
/** The session token from a Cookie header, or null. Reads only our cookie; ignores everything else. */
export function readSessionCookie(cookieHeader: string | null): string | null {
  if (!cookieHeader || cookieHeader.length > 8_192) return null;
  for (const part of cookieHeader.split(";")) {
    const eq = part.indexOf("=");
    if (eq > 0 && part.slice(0, eq).trim() === SESSION_COOKIE) return part.slice(eq + 1).trim();
  }
  return null;
}

/**
 * HttpOnly (no script access), SameSite=Strict (not sent on cross-site requests), Path=/api/llm,
 * and Secure whenever the request arrived over HTTPS (always on Vercel).
 */
export function sessionCookieHeader(token: string, maxAgeSeconds: number, secure: boolean): string {
  return `${SESSION_COOKIE}=${token}; Path=${SESSION_COOKIE_PATH}; Max-Age=${maxAgeSeconds}; HttpOnly; SameSite=Strict${secure ? "; Secure" : ""}`;
}

export function clearSessionCookieHeader(secure: boolean): string {
  return sessionCookieHeader("", 0, secure);
}
// #endregion
