import { describe, expect, it } from "vitest";
import { SHADOWED_TICKET_RULE, TICKET_RULES, TICKET_TASK } from "../../content/prompt-engineering/techniques-presets";
import { evaluateRules, findRuleIssues, formatRules, implies, matchCondition, type RuleSet } from "./decision-rules";

describe("decision rules: evaluation", () => {
  it("matches terms case-insensitively after normalisation", () => {
    expect(matchCondition({ kind: "containsAny", terms: ["Refund"] }, "Please  REFUND me")).toEqual(["refund"]);
    expect(matchCondition({ kind: "containsAll", terms: ["refund", "annual"] }, "refund my monthly plan")).toBeNull();
    expect(matchCondition({ kind: "containsAll", terms: ["refund", "annual"] }, "Refund my annual plan")).toEqual(["refund", "annual"]);
  });

  it("never matches a condition with no usable terms", () => {
    expect(matchCondition({ kind: "containsAll", terms: [] }, "anything")).toBeNull();
    expect(matchCondition({ kind: "containsAny", terms: ["  "] }, "anything")).toBeNull();
  });

  it("uses the first matching rule, in order", () => {
    const decision = evaluateRules(TICKET_RULES, TICKET_TASK.query);
    expect(decision).toEqual({ source: "rule", label: "account-access", ruleId: "r1", matchedTerms: ["can't log in"] });
    const reversed: RuleSet = { ...TICKET_RULES, rules: [...TICKET_RULES.rules].reverse() };
    expect(evaluateRules(reversed, TICKET_TASK.query)).toMatchObject({ label: "billing", ruleId: "r2" });
  });

  it("falls back explicitly when no rule matches", () => {
    expect(evaluateRules(TICKET_RULES, "How do I change my profile photo?")).toEqual({ source: "fallback", label: "other" });
    expect(evaluateRules({ rules: [], fallback: "other" }, "")).toEqual({ source: "fallback", label: "other" });
  });

  it("formats the rules in evaluation order with the fallback last", () => {
    const text = formatRules(TICKET_RULES);
    const lines = text.split("\n");
    expect(lines[0]).toMatch(/in order/);
    expect(lines[1]).toBe('1. If the ticket mentions any of "can\'t log in", "cannot log in", "locked out", "password reset": account-access');
    expect(lines.at(-1)).toBe("Otherwise: other");
    expect(formatRules({ rules: [{ id: "x", condition: { kind: "containsAll", terms: ["a", "b"] }, label: "l" }], fallback: "f" })).toContain('mentions all of "a", "b": l');
  });
});

describe("decision rules: issues", () => {
  it("reports an unreachable rule only when substring semantics prove it", () => {
    const issues = findRuleIssues({ ...TICKET_RULES, rules: [...TICKET_RULES.rules, SHADOWED_TICKET_RULE] });
    expect(issues).toHaveLength(1);
    expect(issues[0]).toMatchObject({ code: "unreachable", ids: ["r1", "r5"] });
    expect(findRuleIssues(TICKET_RULES)).toEqual([]);
  });

  it("implication covers each combination of condition kinds", () => {
    const any = (...terms: string[]) => ({ kind: "containsAny" as const, terms });
    const all = (...terms: string[]) => ({ kind: "containsAll" as const, terms });
    expect(implies(any("charged twice"), any("charged"))).toBe(true);
    expect(implies(any("charged", "refund"), any("charged"))).toBe(false); // "refund" alone does not contain "charged"
    expect(implies(all("refund", "annual"), any("refund"))).toBe(true);
    expect(implies(any("annual refund"), all("refund", "annual"))).toBe(true);
    expect(implies(any("refund"), all("refund", "annual"))).toBe(false);
    expect(implies(all("refund", "annual", "plan"), all("refund", "annual"))).toBe(true);
    expect(implies(all("refund"), all("refund", "annual"))).toBe(false);
    expect(implies(any(), any("x"))).toBe(false);
  });

  it("reports conflicts as errors, duplicates and empty conditions as warnings, errors first", () => {
    const issues = findRuleIssues({
      fallback: "other",
      rules: [
        { id: "a", condition: { kind: "containsAny", terms: ["refund"] }, label: "billing" },
        { id: "e", condition: { kind: "containsAny", terms: [] }, label: "bug" },
        { id: "b", condition: { kind: "containsAny", terms: ["REFUND "] }, label: "billing" },
        { id: "c", condition: { kind: "containsAny", terms: ["refund"] }, label: "other" },
      ],
    });
    expect(issues.map((i) => [i.code, i.severity])).toEqual([
      ["conflict", "error"],
      ["empty-condition", "warning"],
      ["duplicate", "warning"],
    ]);
  });
});
