import { describe, expect, it } from "vitest";
import { RESPONSES } from "../../content/prompt-engineering/reasoning-chaining-presets";
import { MAX_REFINE_ATTEMPTS } from "./chain-plan";
import { checkPlan, checkVerdict, chainingReducer, deriveLatencyView, deriveRefinementView, deriveRoutingView, deriveWorkflowView, initialChainingState, parseDuration, type ChainingAction, type ChainingState } from "./chaining-state";
import { deriveReasoningView, initialReasoningState, reasoningReducer, type ReasoningAction, type ReasoningState } from "./reasoning-state";

const runG = (...actions: ReasoningAction[]): ReasoningState => actions.reduce(reasoningReducer, initialReasoningState());
const runH = (...actions: ChainingAction[]): ChainingState => actions.reduce(chainingReducer, initialChainingState());

describe("Explorer G: reasoning state", () => {
  it("computes finances from the inputs and compares the vote with them", () => {
    const view = deriveReasoningView(runG());
    expect(view.finances?.annualProfit).toBe(10920);
    expect(view.vote.verdict).toEqual({ kind: "strict-majority", answer: "10920", count: 3 });
    expect(view.agreement).toBeCloseTo(0.6);
    expect(view.leaderMatchesComputed).toBe(true);
    expect(view.candidates.map((c) => c.matchesComputed)).toEqual([true, true, false, null, true]);
    expect(view.candidates[3]?.failure).toBe("no “Answer:” line");
  });

  it("covers every verdict, including a majority on a wrong answer", () => {
    const verdict = (id: "majority" | "plurality" | "tie" | "none" | "wrong-majority") => deriveReasoningView(runG({ type: "loadScenario", id }));
    expect(verdict("plurality").vote.verdict.kind).toBe("plurality");
    expect(verdict("tie").vote.verdict).toEqual({ kind: "tie", answers: ["10920", "12120"], count: 2 });
    expect(verdict("tie").leaderMatchesComputed).toBeNull();
    expect(verdict("none").vote.verdict.kind).toBe("no-valid-answers");
    const wrong = verdict("wrong-majority");
    expect(wrong.vote.verdict).toEqual({ kind: "strict-majority", answer: "12120", count: 2 });
    expect(wrong.leaderMatchesComputed).toBe(false);
  });

  it("edits, adds, removes and reorders responses with stable ids and announcements", () => {
    let s = runG({ type: "addCandidate" });
    const added = s.candidates.at(-1);
    expect(added?.text).toBe("");
    expect(s.announcement).toBe("Response 6 added.");
    s = reasoningReducer(s, { type: "editCandidate", id: added?.id ?? "", text: RESPONSES.correct });
    expect(deriveReasoningView(s).vote.verdict).toMatchObject({ kind: "strict-majority", count: 4 });
    s = reasoningReducer(s, { type: "moveCandidate", id: added?.id ?? "", direction: -1 });
    expect(s.candidates.at(-2)?.id).toBe(added?.id);
    expect(s.announcement).toBe("Response 6 moved to position 5 of 6.");
    s = reasoningReducer(s, { type: "moveCandidate", id: s.candidates[0]?.id ?? "", direction: -1 });
    expect(s.announcement).toBe("Response 1 cannot move further.");
    s = reasoningReducer(s, { type: "removeCandidate", id: added?.id ?? "" });
    expect(s.candidates).toHaveLength(5);
    const reloaded = reasoningReducer(s, { type: "loadScenario", id: "tie" });
    expect(reloaded.candidates.every((c) => !s.candidates.some((old) => old.id === c.id))).toBe(true); // ids are never reused
  });

  it("invalid inputs block prompts and comparisons instead of guessing", () => {
    const view = deriveReasoningView(runG({ type: "input", field: "students", text: "many" }));
    expect(view.finances).toBeNull();
    expect(view.prompt).toBe("");
    expect(view.errors[0]?.field).toBe("students");
    expect(view.candidates.every((c) => c.matchesComputed === null)).toBe(true);
    expect(deriveReasoningView(runG({ type: "input", field: "students", text: "many" }, { type: "resetInputs" })).finances?.annualProfit).toBe(10920);
  });

  it("changing an input changes the question and the expected answer", () => {
    const view = deriveReasoningView(runG({ type: "input", field: "students", text: "50" }));
    expect(view.question).toMatch(/50 students/);
    expect(view.expected).toBe(String((50 * 120 - 4850) * 12));
    expect(view.prompt).toContain("50 students");
  });

  it("prompt modes reuse the builder; few-shot adds the worked example", () => {
    const few = deriveReasoningView(runG({ type: "mode", mode: "few-shot-cot" }));
    expect(few.prompt).toContain("Example 1\nQuestion: A swimming club");
    expect(few.promptStats.characters).toBeGreaterThan(few.directStats.characters);
  });

  it("arithmetic examples: correct, incorrect, malformed, division by zero and a wrong source value", () => {
    const working = (id: "correct" | "incorrect" | "malformed" | "division-by-zero" | "wrong-source") => deriveReasoningView(runG({ type: "loadWorking", id })).working;
    expect(working("correct").checks.every((c) => c.status === "correct")).toBe(true);
    expect(working("incorrect").checks.map((c) => c.status)).toEqual(["correct", "wrong", "correct", "correct"]);
    expect(working("malformed").checks.map((c) => c.status)).toEqual(["correct", "unreadable"]);
    expect(working("division-by-zero").checks[1]).toMatchObject({ status: "unreadable", error: "Division by zero." });
    const source = working("wrong-source");
    expect(source.checks.every((c) => c.status === "correct")).toBe(true);
    expect(source.answer).toBe("5160"); // arithmetic passes; only the independent value (10920) exposes it
  });
});

describe("Explorer H: chaining state", () => {
  it("stage checks run real code on the illustrative outputs", () => {
    const view = deriveWorkflowView(runH());
    expect(view.details.map((d) => [d.id, d.kind, d.check?.valid ?? null])).toEqual([
      ["plan", "model", true],
      ["generate", "model", null],
      ["review", "model", true],
      ["validate", "code", true],
    ]);
    expect(view.details.find((d) => d.id === "validate")?.prompt).toBeNull();
    const bad = deriveWorkflowView(runH({ type: "generatorOutput", text: "SELECT id, phone FROM employees;" }));
    expect(bad.details.find((d) => d.id === "validate")?.check?.errors.join(" ")).toMatch(/phone/);
  });

  it("checkPlan and checkVerdict", () => {
    expect(checkPlan("not json", []).errors).toEqual(["The plan is not valid JSON."]);
    expect(checkPlan("[1]", []).errors).toEqual(["The plan must be a JSON object."]);
    expect(checkPlan('{"columns": [], "filter": ""}', []).errors).toHaveLength(2);
    expect(checkPlan('{"columns": ["id", "Salary"], "filter": "x"}', ["salary"]).errors).toEqual(["The plan uses the private column Salary."]);
    expect(checkVerdict("REJECT\nwhy").verdict).toBe("REJECT");
    expect(checkVerdict("Approve").valid).toBe(false);
  });

  it("latency: typed durations are parsed strictly and invalid ones block the schedule", () => {
    expect([parseDuration("1200"), parseDuration(" 0 "), parseDuration(""), parseDuration("-5"), parseDuration("1e3"), parseDuration("600001")].map((n) => (Number.isNaN(n) ? "NaN" : n))).toEqual([1200, 0, "NaN", "NaN", "NaN", "NaN"]);
    const ok = deriveLatencyView(runH());
    expect(ok.schedule?.parallelMs).toBe(3800);
    const bad = deriveLatencyView(runH({ type: "duration", id: "plan", text: "-1" }));
    expect(bad.schedule).toBeNull();
    expect(bad.issues[0]?.message).toMatch(/^Planner: enter whole milliseconds/);
    const weekly = deriveLatencyView(runH({ type: "workflow", id: "weekly" }, { type: "duration", id: "fixtures", text: "3000" }));
    expect([weekly.schedule?.sequentialMs, weekly.schedule?.parallelMs]).toEqual([5905, 3805]);
    expect(deriveLatencyView(runH({ type: "duration", id: "plan", text: "9" }, { type: "resetDurations" })).schedule?.parallelMs).toBe(3800);
  });

  it("routing: rule order decides the branch; the router kind changes the call count", () => {
    const code = deriveRoutingView(runH());
    expect(code.decision).toMatchObject({ label: "account-access", ruleId: "r1" });
    expect([code.calls, code.thisTicketCalls]).toEqual([{ min: 0, max: 1 }, 1]);
    const swapped = deriveRoutingView(runH({ type: "moveRule", id: "r2", direction: -1 }));
    expect(swapped.decision).toMatchObject({ label: "billing", ruleId: "r2" });
    const model = deriveRoutingView(runH({ type: "router", router: "model" }, { type: "ticket", text: "How do I change my photo?" }));
    expect(model.decision.source).toBe("fallback");
    expect([model.calls, model.thisTicketCalls, model.latency]).toEqual([{ min: 1, max: 2 }, 1, { min: 600, max: 1600 }]);
    expect(model.classifierPrompt).toContain("Apply these rules in order");
  });

  it("routing: shadowed rules are reported, and labels are de-duplicated into branches", () => {
    const view = deriveRoutingView(runH({ type: "addShadowedRule" }, { type: "addShadowedRule" }));
    expect(view.issues.map((i) => i.code)).toEqual(["unreachable"]);
    expect(view.labels).toEqual(["account-access", "billing", "bug", "feature-request"]);
    expect(deriveRoutingView(runH({ type: "removeRule", id: "r1" })).decision).toMatchObject({ label: "billing" });
    expect(runH({ type: "removeRule", id: "r1" }, { type: "resetRules" }).rules).toHaveLength(4);
  });

  it("refinement: success, validation failure then success, and exhaustion; the first attempt counts", () => {
    const view = (id: "first-try" | "fixed-after-feedback" | "exhausted", max: number) => deriveRefinementView(runH({ type: "refineScenario", id }, { type: "maxAttempts", value: max }));
    expect(view("first-try", 3).trace).toMatchObject({ outcome: "accepted", attempts: [{ number: 1 }] });
    const fixed = view("fixed-after-feedback", 3);
    expect([fixed.trace.outcome, fixed.trace.attempts.length, fixed.callsThisRun, fixed.msThisRun]).toEqual(["accepted", 3, 6, 7800]);
    expect(fixed.critiques[0]).toMatch(/^REJECT/);
    expect(view("fixed-after-feedback", 2).trace.outcome).toBe("exhausted");
    const exhausted = view("exhausted", MAX_REFINE_ATTEMPTS);
    expect([exhausted.trace.outcome, exhausted.trace.attempts.length]).toEqual(["exhausted", 5]);
    expect(exhausted.calls).toEqual({ min: 2, max: 10 });
    expect(exhausted.trace.attempts.at(-1)?.correction).toBeUndefined();
    expect(view("exhausted", 1).trace.attempts).toHaveLength(1);
  });

  it("ignores attempt limits outside 1 to the maximum", () => {
    for (const value of [0, -1, 1.5, MAX_REFINE_ATTEMPTS + 1, Number.NaN]) expect(runH({ type: "maxAttempts", value }).maxAttempts).toBe(3);
  });
});
