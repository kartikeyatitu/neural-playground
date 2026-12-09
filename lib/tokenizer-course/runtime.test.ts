import { describe, expect, it } from "vitest";
import { LESSON_IDS, LESSON_TESTS, RUNNERS, parseWordCounts, sameValue } from "./runtime";

describe("lesson tests", () => {
  for (const id of LESSON_IDS) {
    describe(id, () => {
      const tests = LESSON_TESTS[id];
      it("has at least three tests", () => expect(tests.length).toBeGreaterThanOrEqual(3));
      for (const test of tests) {
        it(test.call, () => {
          expect(test.run()).toEqual(test.expected);
          expect(sameValue(test.run(), test.expected)).toBe(true);
        });
      }
    });
  }
});

describe("runners", () => {
  for (const id of LESSON_IDS) {
    const runner = RUNNERS[id];
    it(`${id} runs its default input and every sample without throwing`, () => {
      for (const input of [runner.defaultInput, ...runner.samples, ""]) {
        const rows = runner.run(input);
        expect(rows.length).toBeGreaterThan(0);
      }
    });
  }

  it("parses word counts", () => {
    expect({ ...parseWordCounts("hug:10, pug:5 hug:2 junk") }).toEqual({ hug: 12, pug: 5 });
  });
});
