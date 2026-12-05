import { describe, expect, it } from "vitest";
import {
  MODULE_EXPERIENCES,
  getAdjacentModules,
  getExperienceStatus,
  getModule,
  isModuleId,
  moduleHref,
} from "./module-registry";
import { MODULE_IDS, learningModules } from "./modules";

describe("learning module catalogue", () => {
  it("has the eight modules in learning-path order", () => {
    expect(learningModules.map((m) => m.id)).toEqual([...MODULE_IDS]);
    expect(learningModules).toHaveLength(8);
    expect(learningModules.map((m) => m.order)).toEqual([1, 2, 3, 4, 5, 6, 7, 8]);
  });

  it("gives every module an introduction and at least one objective", () => {
    for (const learningModule of learningModules) {
      expect(learningModule.title.trim()).not.toBe("");
      expect(learningModule.summary.trim()).not.toBe("");
      expect(learningModule.introduction.trim()).not.toBe("");
      expect(learningModule.objectives.length).toBeGreaterThan(0);
    }
  });

  it("highlights exactly four modules on the dashboard", () => {
    expect(learningModules.filter((m) => m.featured)).toHaveLength(4);
  });
});

describe("isModuleId / getModule", () => {
  it("accepts every known ID", () => {
    for (const id of MODULE_IDS) {
      expect(isModuleId(id)).toBe(true);
      expect(getModule(id)?.id).toBe(id);
    }
  });

  it.each(["", "unknown", "Tokenization", "tokenization/", " tokenization", "__proto__", "toString"])(
    "rejects %j",
    (value) => {
      expect(isModuleId(value)).toBe(false);
      expect(getModule(value)).toBeUndefined();
    },
  );
});

describe("moduleHref", () => {
  it("builds Learn, Experiment and Implement URLs", () => {
    expect(moduleHref("tokenization")).toBe("/learn/tokenization");
    expect(moduleHref("tokenization", "learn")).toBe("/learn/tokenization");
    expect(moduleHref("tokenization", "experiment")).toBe("/learn/tokenization/experiment");
    expect(moduleHref("llm-inference", "implement")).toBe("/learn/llm-inference/implement");
  });

  it("lists Learn, Experiment and Implement, with Learn at the module root", () => {
    expect(MODULE_EXPERIENCES.map((e) => e.id)).toEqual(["learn", "experiment", "implement"]);
    expect(MODULE_EXPERIENCES.filter((e) => e.segment === null).map((e) => e.id)).toEqual(["learn"]);
  });
});

describe("getExperienceStatus", () => {
  it("previews only the Tokenization experiment", () => {
    expect(getExperienceStatus("tokenization", "experiment")).toBe("preview");
    for (const id of MODULE_IDS.filter((id) => id !== "tokenization")) {
      expect(getExperienceStatus(id, "experiment")).toBe("upcoming");
    }
  });

  it("has Learn available and Implement upcoming for every module", () => {
    for (const id of MODULE_IDS) {
      expect(getExperienceStatus(id, "learn")).toBe("available");
      expect(getExperienceStatus(id, "implement")).toBe("upcoming");
    }
  });
});

describe("getAdjacentModules", () => {
  it("has no previous module at the start of the path", () => {
    const { previous, next } = getAdjacentModules("tokenization");
    expect(previous).toBeUndefined();
    expect(next?.id).toBe("embeddings");
  });

  it("links both neighbours in the middle of the path", () => {
    const { previous, next } = getAdjacentModules("self-attention");
    expect(previous?.id).toBe("positional-encoding");
    expect(next?.id).toBe("multi-head-attention");
  });

  it("has no next module at the end of the path", () => {
    const { previous, next } = getAdjacentModules("llm-inference");
    expect(previous?.id).toBe("transformer-architectures");
    expect(next).toBeUndefined();
  });
});
