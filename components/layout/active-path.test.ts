import { describe, expect, it } from "vitest";
import { isPathActive } from "./active-path";

describe("isPathActive", () => {
  it("exact match only matches the same path", () => {
    expect(isPathActive("/", "/", "exact")).toBe(true);
    expect(isPathActive("/learn", "/", "exact")).toBe(false);
  });

  it("prefix match covers nested routes", () => {
    expect(isPathActive("/learn", "/learn", "prefix")).toBe(true);
    expect(isPathActive("/learn/tokenization", "/learn", "prefix")).toBe(true);
    expect(isPathActive("/learn/tokenization/experiment", "/learn/tokenization", "prefix")).toBe(true);
  });

  it("prefix match respects segment boundaries", () => {
    expect(isPathActive("/learning", "/learn", "prefix")).toBe(false);
    expect(isPathActive("/learn/embeddings", "/learn/embed", "prefix")).toBe(false);
  });
});
