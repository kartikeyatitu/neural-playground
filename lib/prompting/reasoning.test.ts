import { describe, expect, it } from "vitest";
import { ACADEMY_COACHING_RESPONSE, ACADEMY_SAMPLES, ACADEMY_TASK, ACADEMY_WORKED_EXAMPLE } from "../../content/prompt-engineering/techniques-presets";
import { MAX_EXPRESSION_LENGTH, MAX_NESTING, REASONING_GUIDANCE, buildReasoningPrompt, evaluateArithmetic, extractFinalAnswer, normalizeAnswer, sameNumber, verifyCalculations, voteOnAnswers } from "./reasoning";

const samples = (...ids: string[]) => ids.map((id) => ACADEMY_SAMPLES.find((s) => s.id === id)?.response ?? "");

describe("reasoning prompts", () => {
  const base = { instruction: ACADEMY_TASK.instruction, question: ACADEMY_TASK.question };
  it("direct asks for the answer line only; CoT modes ask for visible working", () => {
    const direct = buildReasoningPrompt({ ...base, mode: "direct" });
    const zero = buildReasoningPrompt({ ...base, mode: "zero-shot-cot" });
    expect(direct).not.toMatch(/calculation/);
    expect(zero).toMatch(/expression = result/);
    expect(zero.endsWith(`Question: ${ACADEMY_TASK.question}`)).toBe(true);
  });

  it("few-shot CoT adds worked examples before the question; other modes ignore examples", () => {
    const few = buildReasoningPrompt({ ...base, mode: "few-shot-cot", examples: [ACADEMY_WORKED_EXAMPLE] });
    expect(few).toContain("Example 1\nQuestion: The under-14 squad");
    expect(few.indexOf("Example 1")).toBeLessThan(few.indexOf(`Question: ${ACADEMY_TASK.question}`));
    expect(buildReasoningPrompt({ ...base, mode: "zero-shot-cot", examples: [ACADEMY_WORKED_EXAMPLE] })).not.toContain("Example 1");
  });
});

describe("final-answer extraction", () => {
  it("reads exactly one Answer line", () => {
    expect(extractFinalAnswer("working\nanswer:  20.6 ")).toEqual({ ok: true, answer: "20.6" });
  });
  it("reports empty, missing, multiple and blank answers instead of guessing", () => {
    expect(extractFinalAnswer("  \n")).toEqual({ ok: false, reason: "empty" });
    expect(extractFinalAnswer("The average is about 21.")).toEqual({ ok: false, reason: "missing" });
    expect(extractFinalAnswer("Answer: 20.6\nAnswer: 20.4")).toEqual({ ok: false, reason: "multiple" });
    expect(extractFinalAnswer("Answer:   ")).toEqual({ ok: false, reason: "blank" });
    expect(extractFinalAnswer("My Answer: 3")).toEqual({ ok: false, reason: "missing" });
  });
  it("normalises answers for comparison", () => {
    expect(normalizeAnswer("20.60")).toBe("20.6");
    expect(normalizeAnswer("1,200")).toBe("1200");
    expect(normalizeAnswer(" Billing. ")).toBe("billing");
    expect(normalizeAnswer("20.6 players")).toBe("20.6 players");
  });
});

describe("self-consistency voting", () => {
  it("finds a strict majority counted against all samples, malformed ones included", () => {
    const result = voteOnAnswers(samples("s1", "s2", "s3", "s4", "s5"));
    expect(result.verdict).toEqual({ kind: "strict-majority", answer: ACADEMY_TASK.expected, count: 3 });
    expect(result.invalid).toEqual([{ sample: 3, reason: "missing" }]);
    expect(result.tallies.map((t) => [t.answer, t.count, t.samples])).toEqual([
      ["20.6", 3, [0, 2, 4]],
      ["20.4", 1, [1]],
    ]);
  });

  it("reports a tie without choosing a winner", () => {
    expect(voteOnAnswers(samples("s1", "s2", "s5", "s6")).verdict).toEqual({ kind: "tie", answers: ["20.6", "20.4"], count: 2 });
  });

  it("distinguishes plurality from strict majority", () => {
    const r = voteOnAnswers(["Answer: a", "Answer: a", "Answer: b", "no answer", "Answer: c"]);
    expect(r.verdict).toEqual({ kind: "plurality", answer: "a", count: 2 });
  });

  it("handles no samples and only malformed samples", () => {
    expect(voteOnAnswers([]).verdict).toEqual({ kind: "no-valid-answers" });
    const r = voteOnAnswers(["", "Answer:", "x\nAnswer: 1\nAnswer: 2"]);
    expect(r.verdict).toEqual({ kind: "no-valid-answers" });
    expect(r.invalid.map((i) => i.reason)).toEqual(["empty", "blank", "multiple"]);
  });
});

describe("restricted arithmetic", () => {
  it("evaluates the documented grammar with precedence, brackets and unary minus", () => {
    const value = (s: string) => {
      const r = evaluateArithmetic(s);
      return r.ok ? r.value : r.error;
    };
    expect(value("21 + 19 + 23 + 18 + 22")).toBe(103);
    expect(value("103 / 5")).toBeCloseTo(20.6);
    expect(value("2 + 3 × 4")).toBe(14);
    expect(value("(2 + 3) * 4")).toBe(20);
    expect(value("-3 + 10 ÷ 2")).toBe(2);
    expect(value("1,200 / 4")).toBe(300);
    expect(value("2 - -3")).toBe(5);
  });

  it("rejects anything outside the grammar with a message", () => {
    const error = (s: string) => {
      const r = evaluateArithmetic(s);
      return r.ok ? null : r.error;
    };
    expect(error("")).toMatch(/empty/);
    expect(error("2 ^ 3")).toMatch(/Unexpected character "\^"/);
    expect(error("Math.max(1)")).toMatch(/Unexpected character "M"/);
    expect(error("(1 + 2")).toMatch(/not closed/);
    expect(error("1 +")).toMatch(/ends too early/);
    expect(error("4 / (2 - 2)")).toMatch(/Division by zero/);
    expect(error("1 2")).toMatch(/after the end/);
    expect(error("21, 19")).toMatch(/Unexpected character ","/);
  });

  it("compares numbers after rounding", () => {
    expect(sameNumber(20.6, 103 / 5)).toBe(true);
    expect(sameNumber(0.1 + 0.2, 0.3)).toBe(true);
    expect(sameNumber(20.6, 20.4)).toBe(false);
  });
});

describe("independent calculation checks", () => {
  it("recomputes each calculation line and flags the wrong one", () => {
    const checks = verifyCalculations(ACADEMY_COACHING_RESPONSE);
    expect(checks.map((c) => [c.line, c.expression, c.claimed, c.computed, c.status])).toEqual([
      [1, "4 × 3", 12, 12, "correct"],
      [2, "12 × 1.5", 18, 18, "correct"],
      [3, "18 / 6", 3, 3, "correct"],
      [4, "18 × 40", 760, 720, "wrong"],
    ]);
  });

  it("catches an addition error but not a misread input", () => {
    expect(verifyCalculations(samples("s2")[0] ?? "").map((c) => c.status)).toEqual(["wrong", "correct"]);
    // s6 copied 21 instead of 22: the arithmetic is right, the answer is still wrong.
    expect(verifyCalculations(samples("s6")[0] ?? "").map((c) => c.status)).toEqual(["correct", "correct"]);
  });

  it("ignores assignments and prose, and reports unreadable expressions", () => {
    expect(verifyCalculations("Squad = 24\nThe answer is 5.\nAnswer: 5")).toEqual([]);
    expect(verifyCalculations("Total: 3 + (4 = 7")).toMatchObject([{ status: "unreadable" }]);
    expect(verifyCalculations("Average: 103 / 5 = 20.6.")).toMatchObject([{ status: "correct" }]);
  });
});

describe("parser limits and edge cases", () => {
  const value = (s: string) => {
    const r = evaluateArithmetic(s);
    return r.ok ? r.value : r.error;
  };
  it("follows precedence and nested brackets", () => {
    expect(value("10 - 4 - 3")).toBe(3); // left to right
    expect(value("48 / 4 / 2")).toBe(6);
    expect(value("2 × (3 + (4 - (1 + 1)))")).toBe(10);
    expect(value("((((5))))")).toBe(5);
  });

  it("rejects exponents, over-long and over-nested input", () => {
    expect(value("1e3")).toMatch(/Unexpected character "e"/);
    expect(value("1 + ".repeat(60) + "1")).toMatch(new RegExp(`longer than ${MAX_EXPRESSION_LENGTH}`));
    const ok = "(".repeat(MAX_NESTING) + "1" + ")".repeat(MAX_NESTING);
    expect(value(ok)).toBe(1);
    expect(value("(" + ok + ")")).toMatch(/nested more than/);
    expect(value("-".repeat(MAX_NESTING + 1) + "1")).toMatch(/nested more than/);
  });

  it("reports division by zero inside a calculation line as unreadable", () => {
    expect(verifyCalculations("Per coach: 5760 / 0 = 0")).toMatchObject([{ status: "unreadable", error: "Division by zero." }]);
  });

  it("documents the floating-point policy: equal after rounding to two decimals", () => {
    expect(sameNumber(20.6, 20.61)).toBe(false);
    expect(sameNumber(20.6, 20.604)).toBe(true);
    expect(sameNumber(1 / 3, 0.33)).toBe(true);
    expect(sameNumber(1 / 3, 0.333, 3)).toBe(true);
  });
});

describe("structured and verify-steps prompts", () => {
  const base = { instruction: "x", question: "q" };
  it("each mode adds its own guidance, and all keep the Answer line contract", () => {
    for (const mode of ["direct", "zero-shot-cot", "few-shot-cot", "structured", "verify-steps"] as const) {
      const prompt = buildReasoningPrompt({ ...base, mode });
      expect(prompt).toContain(REASONING_GUIDANCE[mode]);
      expect(prompt).toContain('"Answer:"');
    }
    expect(buildReasoningPrompt({ ...base, mode: "structured" })).toMatch(/name: value/);
    expect(buildReasoningPrompt({ ...base, mode: "verify-steps" })).toMatch(/recalculate each line/);
  });
});
