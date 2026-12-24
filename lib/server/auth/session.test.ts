import { createHash, randomBytes } from "node:crypto";
import { describe, expect, it } from "vitest";
import { parseServerConfig, type Env, type ServerConfig } from "../config/env";
import { clearSessionCookieHeader, createSessionToken, matchAccessCode, readSessionCookie, sessionCookieHeader, verifySessionToken } from "./session";

const CODE = "alice-code-7f3k9q2m5x8w1z4c6v0b";
const sha = (s: string) => createHash("sha256").update(s).digest("hex");
const k1 = randomBytes(32).toString("base64url");
const k2 = randomBytes(32).toString("base64url");
const env: Env = { LLM_ENABLED: "true", LLM_SESSION_KEYS: `k1:${k1}`, LLM_ACCESS_CODES: `alice:${sha(CODE)},bob:${sha("bob-code-a1b2c3d4e5f6g7h8")}:2000` };
function config(over: Env = {}): ServerConfig {
  const r = parseServerConfig({ ...env, ...over });
  if (!r.enabled) throw new Error(r.problems.join(" "));
  return r.config;
}
const NOW = 1_000;

// #region tests-session
describe("access codes", () => {
  it("matches the configured code and nothing else", () => {
    expect(matchAccessCode(CODE, config(), NOW)).toBe("alice");
    expect(matchAccessCode(`${CODE}x`, config(), NOW)).toBeNull();
    expect(matchAccessCode(CODE.toUpperCase(), config(), NOW)).toBeNull();
  });

  it("rejects codes outside the length bounds before hashing, and expired codes", () => {
    expect(matchAccessCode("short", config(), NOW)).toBeNull();
    expect(matchAccessCode("x".repeat(129), config(), NOW)).toBeNull();
    expect(matchAccessCode("bob-code-a1b2c3d4e5f6g7h8", config(), 1_999)).toBe("bob");
    expect(matchAccessCode("bob-code-a1b2c3d4e5f6g7h8", config(), 2_000)).toBeNull();
  });

  it("never matches a revoked code", () => {
    expect(matchAccessCode(CODE, config({ LLM_REVOKED_CODE_IDS: "alice" }), NOW)).toBeNull();
  });
});

describe("signed sessions", () => {
  it("verifies a fresh session and reports its code and times", () => {
    const token = createSessionToken("alice", NOW, config());
    expect(verifySessionToken(token, config(), NOW + 1)).toEqual({ ok: true, session: { codeId: "alice", issuedAt: NOW, expiresAt: NOW + 7_200 } });
  });

  it("rejects missing, malformed and tampered tokens", () => {
    const token = createSessionToken("alice", NOW, config());
    expect(verifySessionToken(null, config(), NOW)).toMatchObject({ reason: "missing" });
    expect(verifySessionToken("garbage", config(), NOW)).toMatchObject({ reason: "malformed" });
    expect(verifySessionToken(token.replace("v1.alice", "v1.bob"), config(), NOW)).toMatchObject({ reason: "bad-signature" });
    const parts = token.split(".");
    parts[3] = String(NOW + 99_999); // extend the expiry without re-signing
    expect(verifySessionToken(parts.join("."), config(), NOW)).toMatchObject({ reason: "bad-signature" });
    // Change a character that carries signature bits (the first one), deterministically.
    const signature = parts[5] ?? "";
    const tampered = [...token.split(".").slice(0, 5), (signature.startsWith("A") ? "B" : "A") + signature.slice(1)].join(".");
    expect(verifySessionToken(tampered, config(), NOW)).toMatchObject({ reason: "bad-signature" });
  });

  it("accepts exactly one spelling of a signature (no non-canonical base64url)", () => {
    const token = createSessionToken("alice", NOW, config());
    const signature = token.split(".")[5] ?? "";
    const alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    // Flipping the lowest bit of the last character only touches the two unused bits: same bytes.
    const last = alphabet[alphabet.indexOf(signature.at(-1) ?? "A") ^ 1] ?? "A";
    const respelled = signature.slice(0, -1) + last;
    expect(Buffer.from(respelled, "base64url").equals(Buffer.from(signature, "base64url"))).toBe(true);
    expect(verifySessionToken(token.slice(0, -1) + last, config(), NOW)).toMatchObject({ reason: "bad-signature" });
  });

  it("expires exactly at its expiry time", () => {
    const token = createSessionToken("alice", NOW, config());
    expect(verifySessionToken(token, config(), NOW + 7_199).ok).toBe(true);
    expect(verifySessionToken(token, config(), NOW + 7_200)).toMatchObject({ reason: "expired" });
  });

  it("is revoked by revoking its code, by a valid-after time, or by its code expiring", () => {
    const token = createSessionToken("alice", NOW, config());
    expect(verifySessionToken(token, config({ LLM_REVOKED_CODE_IDS: "alice" }), NOW)).toMatchObject({ reason: "revoked" });
    expect(verifySessionToken(token, config({ LLM_SESSIONS_VALID_AFTER: String(NOW + 1) }), NOW + 2)).toMatchObject({ reason: "revoked" });
    const bob = createSessionToken("bob", 1_500, config());
    expect(verifySessionToken(bob, config(), 1_999).ok).toBe(true);
    expect(verifySessionToken(bob, config(), 2_000)).toMatchObject({ ok: false });
  });

  it("survives adding a new signing key, and is invalidated when its key is removed", () => {
    const token = createSessionToken("alice", NOW, config());
    const rotated = config({ LLM_SESSION_KEYS: `k2:${k2},k1:${k1}` });
    expect(verifySessionToken(token, rotated, NOW).ok).toBe(true);
    expect(createSessionToken("alice", NOW, rotated)).toContain(".k2.");
    expect(verifySessionToken(token, config({ LLM_SESSION_KEYS: `k2:${k2}` }), NOW)).toMatchObject({ reason: "unknown-key" });
  });

  it("rejects a session lifetime longer than the configured TTL", () => {
    const long = createSessionToken("alice", NOW, config({ LLM_SESSION_TTL_SECONDS: "43200" }));
    expect(verifySessionToken(long, config(), NOW)).toMatchObject({ reason: "expired" });
  });
});

describe("session cookie", () => {
  it("is HttpOnly, SameSite=Strict, scoped to /api/llm, and Secure over HTTPS", () => {
    expect(sessionCookieHeader("t", 60, true)).toBe("np_llm_session=t; Path=/api/llm; Max-Age=60; HttpOnly; SameSite=Strict; Secure");
    expect(sessionCookieHeader("t", 60, false)).not.toContain("Secure");
    expect(clearSessionCookieHeader(true)).toContain("Max-Age=0");
  });

  it("reads only our cookie from the header", () => {
    expect(readSessionCookie("a=1; np_llm_session=tok; b=2")).toBe("tok");
    expect(readSessionCookie("np_llm_session_x=bad")).toBeNull();
    expect(readSessionCookie(null)).toBeNull();
    expect(readSessionCookie("x".repeat(9_000))).toBeNull();
  });
});
// #endregion
