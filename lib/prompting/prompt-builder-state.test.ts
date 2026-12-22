import { describe, expect, it } from "vitest";
import { SQL_PROMPT, getPromptPreset } from "../../content/prompt-engineering/prompt-presets";
import { buildPrompt } from "./prompt-builder";
import { deriveView, initialPromptState, promptBuilderReducer as reduce } from "./prompt-builder-state";

describe("Prompt Builder state", () => {
  it("starts on the SQL example with every component included", () => {
    const state = initialPromptState();
    expect(state.sections).toEqual(SQL_PROMPT);
    expect(state.excluded).toEqual([]);
    expect(deriveView(state).prompt).toBe(buildPrompt(SQL_PROMPT));
  });

  it("edits one component without touching the others or the previous state", () => {
    const before = initialPromptState();
    const after = reduce(before, { type: "edit", id: "task", text: "List departments." });
    expect(after.sections.task).toBe("List departments.");
    expect(after.sections.role).toBe(before.sections.role);
    expect(before.sections.task).toBe(SQL_PROMPT.task);
  });

  it("toggles a component off and on again (ablation)", () => {
    const off = reduce(initialPromptState(), { type: "toggle", id: "constraints" });
    expect(off.excluded).toEqual(["constraints"]);
    expect(deriveView(off).prompt).not.toContain("CONSTRAINTS");
    expect(reduce(off, { type: "toggle", id: "constraints" }).excluded).toEqual([]);
  });

  it("explains what a removed component leaves open, using the preset's note while the text is unedited", () => {
    const off = reduce(initialPromptState(), { type: "toggle", id: "constraints" });
    expect(deriveView(off).removed[0]?.leftOpen).toBe(getPromptPreset("sql").ablationNotes.constraints);
    const edited = reduce(reduce(initialPromptState(), { type: "edit", id: "constraints", text: "Limit to 10 rows." }), { type: "toggle", id: "constraints" });
    expect(deriveView(edited).removed[0]?.leftOpen).not.toBe(getPromptPreset("sql").ablationNotes.constraints);
  });

  it("does not list an empty component as removed", () => {
    const view = deriveView(reduce(initialPromptState(), { type: "toggle", id: "examples" }));
    expect(view.removed).toEqual([]);
    expect(view.includedCount).toBe(5);
  });

  it("switches presets, and reset restores the current preset with nothing excluded", () => {
    const resume = reduce(initialPromptState(), { type: "preset", presetId: "resume" });
    expect(resume.sections).toEqual(getPromptPreset("resume").config);
    const changed = reduce(reduce(resume, { type: "edit", id: "task", text: "" }), { type: "toggle", id: "role" });
    expect(deriveView(changed).issues.map((i) => i.code)).toContain("missing-task");
    expect(reduce(changed, { type: "reset" })).toEqual(initialPromptState("resume"));
  });

  it("counts characters of the exact text that would be copied", () => {
    const view = deriveView(initialPromptState("support"));
    expect(view.stats.characters).toBe(Array.from(view.prompt).length);
    expect(view.includedCount).toBe(6);
  });
});
