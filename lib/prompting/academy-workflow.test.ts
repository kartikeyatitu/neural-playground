import { describe, expect, it } from "vitest";
import { ACADEMY_DEFAULT_DRAFT, SQL_WORKFLOW, WEEKLY_WORKFLOW } from "../../content/prompt-engineering/reasoning-chaining-presets";
import { academyQuestion, computeAcademyFinances, formatAmount, parseAcademyInputs, type AcademyInputs } from "./academy";
import { evaluateArithmetic, sameNumber } from "./reasoning";
import { scheduleWorkflow, stageLevels, validateWorkflow, type WorkflowStage } from "./workflow";

const inputs = (): AcademyInputs => {
  const parsed = parseAcademyInputs(ACADEMY_DEFAULT_DRAFT);
  if (!parsed.ok) throw new Error("defaults must parse");
  return parsed.inputs;
};

describe("academy inputs", () => {
  it("parses the defaults", () => {
    expect(inputs()).toEqual({ students: 48, monthlyFee: 120, coachingExpenses: 2400, rent: 1800, otherExpenses: 650 });
  });

  it("rejects empty, negative, exponent, separator, fractional-student and oversized values with field messages", () => {
    const parsed = parseAcademyInputs({ students: "4.5", monthlyFee: "-1", coachingExpenses: "1e3", rent: "", otherExpenses: "2000000" });
    expect(parsed.ok).toBe(false);
    if (parsed.ok) return;
    expect(parsed.errors.map((e) => e.field)).toEqual(["students", "monthlyFee", "coachingExpenses", "rent", "otherExpenses"]);
    expect(parsed.errors[3]?.message).toMatch(/empty/);
    expect(parsed.errors[4]?.message).toMatch(/at most 1,000,000/);
    expect(parseAcademyInputs({ ...ACADEMY_DEFAULT_DRAFT, monthlyFee: "1,200" }).ok).toBe(false);
    expect(parseAcademyInputs({ ...ACADEMY_DEFAULT_DRAFT, monthlyFee: "99.999" }).ok).toBe(false);
    expect(parseAcademyInputs({ ...ACADEMY_DEFAULT_DRAFT, monthlyFee: " 99.50 " }).ok).toBe(true);
  });
});

describe("academy finances (independent computation)", () => {
  it("computes revenue, expenses, profit and annual profit", () => {
    const f = computeAcademyFinances(inputs());
    expect([f.revenue, f.expenses, f.profit, f.annualProfit]).toEqual([5760, 4850, 910, 10920]);
    expect(f.steps.map((s) => s.expression)).toEqual(["48 × 120", "2400 + 1800 + 650", "5760 - 4850", "910 × 12"]);
  });

  it("every step's expression evaluates to its value with the restricted parser", () => {
    for (const draft of [ACADEMY_DEFAULT_DRAFT, { students: "7", monthlyFee: "99.99", coachingExpenses: "100.10", rent: "0.2", otherExpenses: "0.1" }, { students: "3", monthlyFee: "10", coachingExpenses: "500", rent: "0", otherExpenses: "0" }]) {
      const parsed = parseAcademyInputs(draft);
      if (!parsed.ok) throw new Error("must parse");
      for (const step of computeAcademyFinances(parsed.inputs).steps) {
        const r = evaluateArithmetic(step.expression);
        expect(r.ok && sameNumber(r.value, step.value), `${step.expression} = ${step.value}`).toBe(true);
      }
    }
  });

  it("works in cents, so decimals do not drift, and losses are negative", () => {
    const parsed = parseAcademyInputs({ students: "3", monthlyFee: "0.1", coachingExpenses: "0.2", rent: "0", otherExpenses: "0" });
    if (!parsed.ok) throw new Error("must parse");
    const f = computeAcademyFinances(parsed.inputs);
    expect(f.revenue).toBe(0.3); // 3 × 0.1 in floating point is 0.30000000000000004
    expect(f.profit).toBe(0.1);
    const loss = parseAcademyInputs({ students: "3", monthlyFee: "10", coachingExpenses: "500", rent: "0", otherExpenses: "0" });
    if (!loss.ok) throw new Error("must parse");
    expect(computeAcademyFinances(loss.inputs).annualProfit).toBe(-5640);
    expect(formatAmount(-5640)).toBe("-5640");
    expect(formatAmount(99.5)).toBe("99.5");
  });

  it("builds the question from the inputs", () => {
    expect(academyQuestion(inputs())).toMatch(/^Our academy has 48 students paying 120 per month each\..*annual profit/);
  });
});

describe("workflow graphs", () => {
  const stage = (id: string, dependsOn: string[] = [], hypotheticalMs = 100, kind: "model" | "code" = "model"): WorkflowStage => ({ id, label: id, kind, dependsOn, hypotheticalMs });

  it("accept the presets", () => {
    expect(validateWorkflow(SQL_WORKFLOW)).toEqual([]);
    expect(validateWorkflow(WEEKLY_WORKFLOW)).toEqual([]);
  });

  it("report empty workflows, duplicates, unknown, self and forward dependencies, and invalid durations", () => {
    expect(validateWorkflow([]).map((i) => i.code)).toEqual(["empty"]);
    const codes = validateWorkflow([stage("a", ["b"]), stage("b"), stage("b"), stage("c", ["c"]), stage("d", ["zzz"]), stage("e", [], -5), stage("f", [], Number.NaN), stage("g", [], Number.POSITIVE_INFINITY)]).map((i) => i.code);
    expect(codes).toEqual(["forward-dependency", "duplicate-id", "self-dependency", "unknown-dependency", "invalid-duration", "invalid-duration", "invalid-duration"]);
  });

  it("SQL workflow: the validator only needs the SQL, so it runs alongside the reviewer", () => {
    const s = scheduleWorkflow(SQL_WORKFLOW);
    expect(s.sequentialMs).toBe(1200 + 1500 + 1100 + 5);
    expect(s.parallelMs).toBe(1200 + 1500 + 1100);
    expect(s.parallel.find((x) => x.id === "validate")).toEqual({ id: "validate", start: 2700, end: 2705 });
    expect(s.criticalPath).toEqual(["plan", "generate", "review"]);
    expect([s.modelCalls, s.codeStages]).toEqual([3, 1]);
  });

  it("weekly report: only independent summaries overlap; the combine call waits for the check", () => {
    const s = scheduleWorkflow(WEEKLY_WORKFLOW);
    expect(s.sequentialMs).toBe(4405);
    expect(s.parallelMs).toBe(1500 + 5 + 800);
    expect(s.criticalPath).toEqual(["fixtures", "check-summaries", "combine"]);
    expect(s.sequential.map((x) => x.start)).toEqual([0, 1200, 2100, 3600, 3605]);
  });

  it("a fully dependent chain gains nothing from parallel execution", () => {
    const s = scheduleWorkflow([stage("a"), stage("b", ["a"]), stage("c", ["b"])]);
    expect(s.parallelMs).toBe(s.sequentialMs);
  });

  it("zero-duration stages and levels for layout", () => {
    expect(scheduleWorkflow([stage("a", [], 0)]).parallelMs).toBe(0);
    expect(stageLevels(SQL_WORKFLOW)).toEqual([
      { id: "plan", level: 0 },
      { id: "generate", level: 1 },
      { id: "review", level: 2 },
      { id: "validate", level: 2 },
    ]);
  });
});
