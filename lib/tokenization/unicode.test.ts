import { describe, expect, it } from "vitest";
import { analyzeGraphemes, byteRole, countWords, formatCodePoint, showWhitespace, spokenText, textStats, unicodeObservations, utf8BytesOf } from "./unicode";

describe("textStats", () => {
  it("counts ASCII the same in every unit", () => {
    expect(textStats("cat")).toEqual({ utf16Units: 3, codePoints: 3, graphemes: 3, utf8Bytes: 3, words: 1 });
  });

  it("does not treat .length as the character count for emoji", () => {
    const stats = textStats("😀");
    expect(stats.utf16Units).toBe(2);
    expect(stats.codePoints).toBe(1);
    expect(stats.utf8Bytes).toBe(4);
  });

  it("counts a skin-tone emoji as one visible character made of two code points", () => {
    const stats = textStats("👋🏽");
    expect(stats.graphemes).toBe(1);
    expect(stats.codePoints).toBe(2);
    expect(stats.utf8Bytes).toBe(8);
  });

  it("uses three UTF-8 bytes per Devanagari code point", () => {
    const stats = textStats("नमस्ते");
    expect(stats.codePoints).toBe(6);
    expect(stats.utf8Bytes).toBe(18);
    expect(stats.words).toBe(1);
  });
});

describe("analyzeGraphemes", () => {
  it("breaks characters into code points and bytes with running byte offsets", () => {
    const [a, hindi, flag] = analyzeGraphemes("aन🇮🇳");
    expect(a?.codePoints[0]?.bytes).toEqual([0x61]);
    expect(hindi?.byteStart).toBe(1);
    expect(hindi?.codePoints[0]).toMatchObject({ codePoint: "U+0928", bytes: [0xe0, 0xa4, 0xa8] });
    expect(flag?.byteStart).toBe(4);
    expect(flag?.codePoints).toHaveLength(2);
    expect(flag?.codePoints[0]?.utf16Units).toBe(2);
  });
});

describe("helpers", () => {
  it("encodes with TextEncoder", () => {
    expect(utf8BytesOf("é")).toEqual([0xc3, 0xa9]);
  });

  it("classifies UTF-8 byte roles", () => {
    expect(byteRole(0x61)).toBe("ascii");
    expect(byteRole(0xe0)).toBe("lead");
    expect(byteRole(0xa4)).toBe("continuation");
  });

  it("formats code points", () => {
    expect(formatCodePoint("A")).toBe("U+0041");
    expect(formatCodePoint("😀")).toBe("U+1F600");
  });

  it("makes whitespace visible and speakable", () => {
    expect(showWhitespace(" a\n\tb")).toBe("␣a↵⇥b");
    expect(spokenText(" cat")).toBe("space cat");
    expect(spokenText("▁the")).toBe("word boundary the");
  });

  it("counts words in mixed scripts", () => {
    expect(countWords("Hello दुनिया! 🚀")).toBe(2);
  });
});

describe("unicodeObservations", () => {
  const ids = (text: string) => unicodeObservations(text).map((observation) => observation.id);

  it("finds nothing unusual in plain ASCII", () => {
    expect(ids("hello")).toEqual([]);
  });

  it("explains decomposed accents", () => {
    expect(ids("café")).toEqual(["not-nfc", "combining-mark"]);
    expect(ids("café")).toEqual([]);
  });

  it("explains emoji sequences", () => {
    expect(ids("👨‍👩‍👧")).toEqual(["zero-width-joiner", "astral"]);
    expect(ids("👋🏽")).toEqual(["emoji-modifier", "astral"]);
  });

  it("flags lone surrogates", () => {
    expect(ids("x\uD800y")).toContain("lone-surrogate");
  });
});
