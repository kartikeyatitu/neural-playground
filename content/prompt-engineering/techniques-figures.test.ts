import { describe, expect, it } from "vitest";
import type { PromptingFigure } from "./figure-types";
import * as FIGURES from "./techniques-figures";
import {
  FIG_CALCULATION_CHECK,
  FIG_CHAIN_PATTERNS,
  FIG_CONTRASTIVE,
  FIG_DECISION_RULES,
  FIG_DECOMPOSITION,
  FIG_EXAMPLE_BIAS,
  FIG_PERSONA_PLACEMENT,
  FIG_SELF_CONSISTENCY,
  FIG_SELF_CONSISTENCY_PROMPTS,
  FIG_SHOT_SPECTRUM,
  FIG_TECHNIQUE_MAP,
  FIG_TRUST_ZONES,
  FIG_VERIFY_LOOP,
  FIG_VERIFY_PROMPTS,
} from "./techniques-figures";
import { DELIMITER_INPUT } from "./techniques-presets";

function as<K extends PromptingFigure["kind"]>(figure: PromptingFigure, kind: K): Extract<PromptingFigure, { kind: K }> {
  if (figure.kind !== kind) throw new Error(`expected ${kind}, got ${figure.kind}`);
  return figure as Extract<PromptingFigure, { kind: K }>;
}

describe("Prompting Techniques figures", () => {
  it("shot spectrum: zero, one and few shot, each longer than the last", () => {
    const { variants } = as(FIG_SHOT_SPECTRUM, "shotSpectrum");
    expect(variants.map((v) => v.technique)).toEqual(["zero-shot", "one-shot", "few-shot"]);
    expect(variants.map((v) => v.examples)).toEqual([0, 1, 4]);
    for (let i = 1; i < variants.length; i++) expect(variants[i]?.characters ?? 0).toBeGreaterThan(variants[i - 1]?.characters ?? 0);
    for (const v of variants) expect(v.characters).toBe(Array.from(v.prompt).length);
  });

  it("persona placement: same words, different message roles", () => {
    const f = as(FIG_PERSONA_PLACEMENT, "personaPlacement");
    expect(f.asSystem.map((m) => m.role)).toEqual(["system", "user"]);
    expect(f.inUserMessage[0]?.content).toContain(f.asSystem[0]?.content ?? "x");
  });

  it("trust zones: segments rebuild the document exactly, and the XML keeps one real closing tag", () => {
    const f = as(FIG_TRUST_ZONES, "trustZones");
    expect(f.document.segments.map((s) => s.text).join("")).toBe(DELIMITER_INPUT.documents[0]?.content);
    expect(f.document.segments.filter((s) => s.hint).length).toBeGreaterThanOrEqual(3);
    expect(f.xml.split("</document>").length - 1).toBe(1);
  });

  it("contrastive, decomposition and verify figures use the presets", () => {
    expect(as(FIG_CONTRASTIVE, "contrastive").examples.map((e) => e.kind)).toEqual(["positive", "positive", "negative", "negative"]);
    expect(as(FIG_DECOMPOSITION, "decomposition").steps).toHaveLength(5);
    const v = as(FIG_VERIFY_LOOP, "verifyLoop");
    expect(v.outcome).toBe("accepted");
    expect(v.attempts.map((a) => a.status)).toEqual(["rejected", "rejected", "accepted"]);
  });

  it("prompt variants: lengths are computed from the prompt text, and every variant is non-empty", () => {
    const variants = Object.values(FIGURES).flatMap((f) => (f.kind === "promptVariants" ? [f] : []));
    expect(variants.length).toBeGreaterThanOrEqual(9);
    for (const f of variants) {
      expect(f.variants.length, f.caption).toBeGreaterThanOrEqual(2);
      expect(f.changes.length, f.caption).toBeGreaterThan(0);
      for (const v of f.variants) {
        expect(v.prompt.trim(), v.label).not.toBe("");
        expect(v.characters).toBe(Array.from(v.prompt).length);
      }
    }
  });

  it("self-consistency prompts: the same text, more requests", () => {
    const [before, after] = as(FIG_SELF_CONSISTENCY_PROMPTS, "promptVariants").variants;
    expect(after?.prompt).toBe(before?.prompt);
    expect(after?.requests).not.toBe(before?.requests);
  });

  it("technique map: three zones, and the note says weights do not change", () => {
    const f = as(FIG_TECHNIQUE_MAP, "techniqueMap");
    expect(f.zones.map((z) => z.title)).toEqual(["Inside one prompt", "Across several requests", "In application code"]);
    expect(f.zones[1]?.techniques).toContain("Self-consistency sampling");
    expect(f.note).toMatch(/weights/);
  });

  it("decision rules: decisions and the unreachable-rule issue are computed", () => {
    const f = as(FIG_DECISION_RULES, "decisionRules");
    expect(f.decisions.map((d) => d.label)).toEqual(["account-access", "billing", "bug", "account-access", "other"]);
    expect(f.decisions.at(-1)?.decidedBy).toBe("fallback");
    expect(f.issue).toMatch(/can never fire/);
  });

  it("example bias: counts add up to each set's size", () => {
    const f = as(FIG_EXAMPLE_BIAS, "exampleBias");
    for (const set of f.sets) expect(set.counts.reduce((a, b) => a + b, 0)).toBe(set.total);
    expect(f.sets[0]?.counts).toEqual([4, 1, 0, 0, 0]);
    expect(f.sets[0]?.lastLabel).toBe("billing");
  });

  it("self-consistency: a strict majority and an explicit tie", () => {
    const [five, four] = as(FIG_SELF_CONSISTENCY, "selfConsistency").scenarios;
    expect(five?.verdict).toMatch(/^Strict majority: 20\.6 \(3 of 5/);
    expect(five?.samples.find((s) => s.id === "s4")?.extracted).toBe("none (missing)");
    expect(four?.verdict).toMatch(/^Tie: 20\.6 and 20\.4/);
    expect(four?.samples.find((s) => s.id === "s6")?.checks).toBe("2 of 2 calculations correct");
  });

  it("calculation check: one wrong line, the answer line not checked", () => {
    const f = as(FIG_CALCULATION_CHECK, "calculationCheck");
    expect(f.lines.map((l) => l.status)).toEqual(["correct", "correct", "correct", "wrong", "not-checked"]);
    expect(f.lines[3]?.detail).toBe("18 × 40 is 720, not 760");
  });

  it("chain patterns: computed counts and hypothetical latency", () => {
    const f = as(FIG_CHAIN_PATTERNS, "chainPatterns");
    expect(f.patterns.map((p) => [p.id, p.calls, p.latency])).toEqual([
      ["sequential", "2", "2700 ms"],
      ["parallel", "4", "2300 ms"],
      ["route", "1–2", "600–1700 ms"],
      ["refine", "1–3", "1300–3900 ms"],
    ]);
    expect(f.comparison).toMatchObject({ sequentialMs: 4400, parallelMs: 2300, combineMs: 800 });
    expect(f.comparison.calls.reduce((a, c) => a + c.ms, 0) + f.comparison.combineMs).toBe(f.comparison.sequentialMs);
    expect(f.note).toMatch(/hypothetical/i);
  });

  it("verify prompts: the correction lists the errors found in attempt 1", () => {
    const attempt1 = as(FIG_VERIFY_LOOP, "verifyLoop").attempts[0];
    const correction = as(FIG_VERIFY_PROMPTS, "promptVariants").variants[1]?.prompt ?? "";
    for (const e of attempt1?.errors ?? []) expect(correction).toContain(e);
  });
});
