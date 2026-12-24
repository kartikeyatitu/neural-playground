import { existsSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { getLesson } from "./lessons";
import { findWorkspace, getCurriculumGroup, getCurriculumGroups, getModule, isHrefAvailable, moduleHref, moduleNumberLabel, requireModule } from "./module-registry";
import { CURRICULUM_GROUPS, CURRICULUM_GROUP_IDS, MODULE_IDS, learningModules } from "./modules";

describe("curriculum groups", () => {
  it("lists the five phases in order", () => {
    expect(getCurriculumGroups().map((g) => [g.phase, g.title])).toEqual([
      [1, "LLM Fundamentals"],
      [2, "Prompt Engineering"],
      [3, "RAG and Retrieval"],
      [4, "Agentic AI and MCP"],
      [5, "Practical AI Projects"],
    ]);
  });

  it("puts every module in exactly one group, with each group's modules consecutive and groups in phase order", () => {
    const groupIndexes = learningModules.map((m) => CURRICULUM_GROUP_IDS.indexOf(m.group));
    expect(groupIndexes.every((index) => index >= 0)).toBe(true);
    expect([...groupIndexes].sort((a, b) => a - b)).toEqual(groupIndexes);
    expect(getCurriculumGroups().flatMap((g) => g.modules.map((m) => m.id))).toEqual([...MODULE_IDS]);
  });

  it("keeps the eight LLM Fundamentals modules, unchanged in order and fully available", () => {
    const fundamentals = getCurriculumGroup("llm-fundamentals");
    expect(fundamentals.modules.map((m) => m.id)).toEqual(["tokenization", "embeddings", "positional-encoding", "self-attention", "multi-head-attention", "transformer-blocks", "transformer-architectures", "llm-inference"]);
    expect(fundamentals.upcoming).toEqual([]);
    expect(fundamentals.total).toBe(8);
    for (const m of fundamentals.modules) expect(m.availability).toEqual({ learn: "lesson", experiment: true, implement: true });
  });

  it("has Prompt Engineering available with three built modules and nine upcoming topics", () => {
    const group = getCurriculumGroup("prompt-engineering");
    expect(group.status).toBe("available");
    expect(group.modules.map((m) => m.title)).toEqual(["Prompt Fundamentals", "Messages and Roles", "Prompting Techniques"]);
    expect(group.upcoming).toHaveLength(9);
    expect(group.upcoming).not.toContain("Prompting Techniques");
    expect(group.total).toBe(12);
    for (const m of group.modules) {
      expect(m.availability).toEqual({ learn: "lesson", experiment: true, implement: true });
      expect(getLesson(m.id)?.moduleId).toBe(m.id);
    }
  });

  it("marks the later phases as upcoming, with topics but no modules", () => {
    for (const id of ["rag-retrieval", "agentic-ai-mcp", "practical-ai-projects"] as const) {
      const group = getCurriculumGroup(id);
      expect(group.status, id).toBe("upcoming");
      expect(group.modules, id).toEqual([]);
      expect(group.upcoming.length, id).toBeGreaterThan(0);
    }
  });

  it("never makes an upcoming topic routable: no topic is a module ID, and its would-be URL is not available", () => {
    for (const group of CURRICULUM_GROUP_IDS) {
      for (const topic of CURRICULUM_GROUPS[group].upcoming) {
        const slug = topic.toLowerCase().replace(/[^a-z0-9]+/g, "-");
        expect(getModule(slug), topic).toBeUndefined();
        expect(isHrefAvailable(`/learn/${slug}`), topic).toBe(false);
      }
    }
  });

  it("has unique upcoming topics across the whole curriculum", () => {
    const topics = CURRICULUM_GROUP_IDS.flatMap((id) => CURRICULUM_GROUPS[id].upcoming);
    expect(topics.filter((t, i) => topics.indexOf(t) !== i)).toEqual([]);
  });

  it("numbers modules within their group, out of the group's planned size", () => {
    expect(moduleNumberLabel(requireModule("llm-inference"))).toBe("Module 08 of 08");
    expect(moduleNumberLabel(requireModule("prompt-fundamentals"))).toBe("Module 01 of 12");
    expect(moduleNumberLabel(requireModule("messages-and-roles"))).toBe("Module 02 of 12");
    expect(moduleNumberLabel(requireModule("prompting-techniques"))).toBe("Module 03 of 12");
  });

  it("serves the new modules at their dedicated routes, and keeps every existing route", () => {
    expect(moduleHref("prompt-fundamentals")).toBe("/learn/prompt-fundamentals");
    expect(moduleHref("prompt-fundamentals", "experiment")).toBe("/learn/prompt-fundamentals/experiment");
    expect(moduleHref("messages-and-roles", "implement")).toBe("/learn/messages-and-roles/implement");
    expect(moduleHref("tokenization", "implement")).toBe("/learn/tokenization/implement");
    for (const id of MODULE_IDS) for (const e of ["learn", "experiment", "implement"] as const) expect(isHrefAvailable(moduleHref(id, e)), `${id} ${e}`).toBe(true);
  });

  it("only lists earlier modules as prerequisites of the new modules", () => {
    expect(requireModule("prompt-fundamentals").prerequisites).toEqual(["llm-inference"]);
    expect(requireModule("messages-and-roles").prerequisites).toEqual(["prompt-fundamentals"]);
    expect(requireModule("prompting-techniques").prerequisites).toEqual(["messages-and-roles"]);
  });
});

describe("curriculum workspaces", () => {
  it("lists Prompt Studio as the only workspace, unnumbered, in Prompt Engineering", () => {
    const all = CURRICULUM_GROUP_IDS.flatMap((id) => CURRICULUM_GROUPS[id].workspaces.map((w) => [id, w.title, w.href]));
    expect(all).toEqual([["prompt-engineering", "Prompt Studio", "/playground/prompt-studio"]]);
    expect(getCurriculumGroup("prompt-engineering").total).toBe(12);
  });

  it("never treats a workspace as a module, and every workspace href is a built route", () => {
    for (const id of CURRICULUM_GROUP_IDS) {
      for (const workspace of CURRICULUM_GROUPS[id].workspaces) {
        expect(getModule(workspace.href.split("/").pop() ?? ""), workspace.title).toBeUndefined();
        expect(existsSync(`app/(workspace)${workspace.href}/page.tsx`), workspace.href).toBe(true);
      }
    }
  });

  it("finds the workspace for its own path and paths below it, and nothing else", () => {
    expect(findWorkspace("/playground/prompt-studio")?.title).toBe("Prompt Studio");
    expect(findWorkspace("/playground/prompt-studio/x")?.title).toBe("Prompt Studio");
    expect(findWorkspace("/playground/prompt-studio-other")).toBeUndefined();
    expect(findWorkspace("/learn/prompting-techniques")).toBeUndefined();
  });
});
