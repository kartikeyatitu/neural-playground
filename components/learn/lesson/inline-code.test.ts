import { describe, expect, it } from "vitest";
import { parseInlineCode } from "./inline-code";

describe("parseInlineCode", () => {
  it("returns plain text unchanged", () => {
    expect(parseInlineCode("No code here.")).toEqual([{ kind: "text", value: "No code here." }]);
  });

  it("extracts code spans and keeps their inner spaces", () => {
    expect(parseInlineCode("so ` cat` and `cat` differ")).toEqual([
      { kind: "text", value: "so " },
      { kind: "code", value: " cat" },
      { kind: "text", value: " and " },
      { kind: "code", value: "cat" },
      { kind: "text", value: " differ" },
    ]);
  });

  it("handles code at the start and end", () => {
    expect(parseInlineCode("`<s>`, `</s>`")).toEqual([
      { kind: "code", value: "<s>" },
      { kind: "text", value: ", " },
      { kind: "code", value: "</s>" },
    ]);
  });

  it("treats an unmatched backtick as text", () => {
    expect(parseInlineCode("a ` b")).toEqual([{ kind: "text", value: "a ` b" }]);
  });
});
