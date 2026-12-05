import { describe, expect, it } from "vitest";

describe("test harness", () => {
  it("runs TypeScript tests in Node", () => {
    expect(1 + 1).toBe(2);
  });
});
