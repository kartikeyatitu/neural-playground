import { describe, expect, it } from "vitest";
import { PERSONA_TASK, SCIM_TASK } from "../../content/prompt-engineering/techniques-presets";
import {
  contrastiveReducer,
  decompositionReducer,
  delimiterReducer,
  deriveContrastiveView,
  deriveDecompositionView,
  deriveDelimiterView,
  derivePersonaView,
  deriveShotView,
  deriveVerifyView,
  initialContrastiveState,
  initialDecompositionState,
  initialDelimiterState,
  initialPersonaState,
  initialShotState,
  initialVerifyState,
  personaReducer,
  shotReducer,
  verifyReducer,
} from "./techniques-state";

const ids = (items: readonly { id: string }[]) => items.map((i) => i.id);

describe("shot comparison state", () => {
  it("starts few-shot with four active examples and a clean set", () => {
    const view = deriveShotView(initialShotState());
    expect(view.technique).toBe("few-shot");
    expect(view.active).toHaveLength(4);
    expect(view.issues).toEqual([]);
    expect(view.stats.characters).toBeGreaterThan(view.zeroShotStats.characters);
  });

  it("mode buttons switch examples on and off; the technique is derived from the result", () => {
    const zero = shotReducer(initialShotState(), { type: "mode", technique: "zero-shot" });
    expect(deriveShotView(zero).technique).toBe("zero-shot");
    expect(deriveShotView(zero).prompt).toBe(deriveShotView(zero).zeroShot);
    const one = shotReducer(zero, { type: "mode", technique: "one-shot" });
    expect(ids(deriveShotView(one).active)).toEqual(["d1"]);
    const few = shotReducer(one, { type: "mode", technique: "few-shot" });
    expect(deriveShotView(few).active).toHaveLength(5);
    // Toggling one example off in one-shot mode makes the prompt zero-shot: derived, not stored.
    expect(deriveShotView(shotReducer(one, { type: "toggle", id: "d1" })).technique).toBe("zero-shot");
  });

  it("adds blank examples that do not count until filled, and never reuses IDs", () => {
    let s = shotReducer(initialShotState(), { type: "add" });
    expect(ids(s.demonstrations).at(-1)).toBe("d7");
    expect(deriveShotView(s).active).toHaveLength(4);
    s = shotReducer(s, { type: "edit", id: "d7", field: "input", text: "Hi" });
    expect(deriveShotView(s).issues.map((i) => i.code)).toEqual(["incomplete"]);
    s = shotReducer(shotReducer(s, { type: "remove", id: "d7" }), { type: "add" });
    expect(ids(s.demonstrations).at(-1)).toBe("d8");
  });

  it("reorders with announcements, including at the edges", () => {
    const s = shotReducer(initialShotState(), { type: "move", id: "d2", direction: -1 });
    expect(ids(s.demonstrations).slice(0, 2)).toEqual(["d2", "d1"]);
    expect(s.announcement).toBe("Example 2 moved to position 1 of 5.");
    expect(shotReducer(initialShotState(), { type: "move", id: "d1", direction: -1 }).announcement).toBe("Example 1 cannot move further.");
  });

  it("adds the conflicting example once, and the conflict is reported as an error", () => {
    const s = shotReducer(initialShotState(), { type: "addConflict" });
    expect(shotReducer(s, { type: "addConflict" })).toBe(s);
    expect(deriveShotView(s).issues[0]).toMatchObject({ code: "conflicting", severity: "error", ids: ["d2", "d6"] });
  });

  it("reset restores the preset", () => {
    const s = shotReducer(shotReducer(initialShotState(), { type: "query", text: "x" }), { type: "reset" });
    expect({ ...s, announcement: "" }).toEqual(initialShotState());
  });
});

describe("persona state", () => {
  it("compares two personas and ignores unknown selections", () => {
    const view = derivePersonaView(initialPersonaState(), PERSONA_TASK);
    expect(view.compared.map((c) => c.persona.id)).toEqual(["database", "security"]);
    expect(personaReducer(initialPersonaState(), { type: "select", side: "left", id: "nobody" })).toEqual(initialPersonaState());
    const edited = personaReducer(initialPersonaState(), { type: "edit", id: "database", instruction: "You are terse." });
    expect(derivePersonaView(edited, PERSONA_TASK).compared[0]?.prompt).toContain("ROLE\nYou are terse.");
    expect(derivePersonaView(edited, PERSONA_TASK).placements?.asSystem[0]?.content).toBe("You are terse.");
  });
});

describe("contrastive state", () => {
  it("starts clean, flags a contradiction once added, and keeps the input last", () => {
    expect(deriveContrastiveView(initialContrastiveState(), SCIM_TASK).issues).toEqual([]);
    const s = contrastiveReducer(initialContrastiveState(), { type: "addContradiction" });
    expect(deriveContrastiveView(s, SCIM_TASK).issues.map((i) => i.code)).toEqual(["contradiction", "missing-explanation"]);
    expect(deriveContrastiveView(s, SCIM_TASK).prompt.endsWith("INPUT\nwork_phone")).toBe(true);
  });
  it("changes kind, adds, removes and moves", () => {
    let s = contrastiveReducer(initialContrastiveState(), { type: "kind", id: "c3", kind: "positive" });
    expect(s.examples.find((e) => e.id === "c3")?.kind).toBe("positive");
    s = contrastiveReducer(s, { type: "add", kind: "negative" });
    expect(ids(s.examples).at(-1)).toBe("c6");
    s = contrastiveReducer(s, { type: "move", id: "c6", direction: 1 });
    expect(s.announcement).toBe("Example 5 cannot move further.");
    expect(ids(contrastiveReducer(s, { type: "remove", id: "c1" }).examples)).not.toContain("c1");
  });
});

describe("delimiter state", () => {
  it("formats the same input in each style and finds the injected phrases", () => {
    const xml = deriveDelimiterView(initialDelimiterState());
    expect(xml.prompt.startsWith("<prompt>")).toBe(true);
    expect(xml.hints.length).toBeGreaterThanOrEqual(3);
    const json = deriveDelimiterView(delimiterReducer(initialDelimiterState(), { type: "style", style: "json" }));
    expect(() => JSON.parse(json.prompt) as unknown).not.toThrow();
    const md = deriveDelimiterView(delimiterReducer(initialDelimiterState(), { type: "style", style: "markdown" }));
    expect(md.prompt.startsWith("## Instructions")).toBe(true);
    expect(deriveDelimiterView(delimiterReducer(initialDelimiterState(), { type: "edit", field: "content", text: "" })).hints).toEqual([]);
  });
});

describe("decomposition state", () => {
  it("switches presets, edits and reorders steps, and plans one call per usable step", () => {
    expect(deriveDecompositionView(initialDecompositionState()).calls).toHaveLength(5);
    const sql = decompositionReducer(initialDecompositionState(), { type: "preset", presetId: "sql" });
    expect(deriveDecompositionView(sql).calls).toHaveLength(4);
    const moved = decompositionReducer(sql, { type: "move", id: "s4", direction: -1 });
    expect(ids(moved.steps)).toEqual(["s1", "s2", "s4", "s3"]);
    const blank = decompositionReducer(sql, { type: "add" });
    expect(deriveDecompositionView(blank).calls).toHaveLength(4);
  });
});

describe("generate-and-verify state", () => {
  it("each scenario's hand-written candidates reach a valid one on the third attempt", () => {
    for (const id of ["sql", "resume", "ticket"] as const) {
      const trace = deriveVerifyView(initialVerifyState(id));
      expect(trace.outcome, id).toBe("accepted");
      expect(trace.attempts.map((a) => a.status), id).toEqual(["rejected", "rejected", "accepted"]);
    }
  });
  it("a lower attempt limit exhausts the loop; the limit is clamped to 1–3", () => {
    const s = verifyReducer(initialVerifyState("sql"), { type: "maxAttempts", value: 2 });
    expect(deriveVerifyView(s).outcome).toBe("exhausted");
    expect(verifyReducer(s, { type: "maxAttempts", value: 9 }).maxAttempts).toBe(3);
    expect(verifyReducer(s, { type: "maxAttempts", value: 0 }).maxAttempts).toBe(1);
    expect(verifyReducer(s, { type: "maxAttempts", value: Number.NaN }).maxAttempts).toBe(1);
  });
  it("edits a candidate and re-validates; out-of-range edits are ignored", () => {
    const fixed = verifyReducer(initialVerifyState("ticket"), { type: "candidate", index: 0, text: "bug" });
    expect(deriveVerifyView(fixed).attempts).toHaveLength(1);
    expect(verifyReducer(fixed, { type: "candidate", index: 5, text: "x" })).toBe(fixed);
  });
});
