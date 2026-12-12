import { describe, expect, it } from "vitest";
import {
  MODULE_EXPERIENCES,
  getAdjacentModules,
  getExperience,
  getExperienceStatus,
  getModule,
  getPrerequisites,
  isModuleId,
  moduleHref,
} from "./module-registry";
import { getLesson } from "./lessons";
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
  it("reports Tokenization's three experiences as available", () => {
    for (const experience of ["learn", "experiment", "implement"] as const) {
      expect(getExperienceStatus("tokenization", experience)).toBe("available");
    }
  });

  it("reports Embeddings Learn as available, with Experiment and Implement still upcoming", () => {
    expect(getExperienceStatus("embeddings", "learn")).toBe("available");
    expect(getExperienceStatus("embeddings", "experiment")).toBe("upcoming");
    expect(getExperienceStatus("embeddings", "implement")).toBe("upcoming");
  });

  it("reports an overview, not a full lesson, for modules without one", () => {
    for (const id of MODULE_IDS.filter((id) => id !== "tokenization" && id !== "embeddings")) {
      expect(getExperienceStatus(id, "learn")).toBe("overview");
      expect(getExperienceStatus(id, "experiment")).toBe("upcoming");
      expect(getExperienceStatus(id, "implement")).toBe("upcoming");
    }
  });

  it("matches the lesson registry: Learn is available exactly when a lesson exists", () => {
    for (const id of MODULE_IDS) {
      expect(getExperienceStatus(id, "learn") === "available", id).toBe(getLesson(id) !== undefined);
    }
  });
});

describe("MODULE_EXPERIENCES", () => {
  it("describes every experience once, in tab order", () => {
    expect(MODULE_EXPERIENCES.map((experience) => experience.id)).toEqual(["learn", "experiment", "implement"]);
    for (const experience of MODULE_EXPERIENCES) {
      expect(experience.purpose.length).toBeGreaterThan(0);
      expect(experience.upcoming.length).toBeGreaterThan(0);
      expect(getExperience(experience.id)).toBe(experience);
    }
  });
});

describe("getPrerequisites", () => {
  it("has none for the first module", () => {
    expect(getPrerequisites("tokenization")).toEqual([]);
  });

  it("only lists earlier modules, without duplicates", () => {
    for (const learningModule of learningModules) {
      const prerequisites = getPrerequisites(learningModule.id);
      expect(prerequisites.length, learningModule.id).toBe(learningModule.prerequisites.length);
      for (const prerequisite of prerequisites) {
        expect(prerequisite.order, `${learningModule.id} needs ${prerequisite.id}`).toBeLessThan(learningModule.order);
      }
      const ids = prerequisites.map((prerequisite) => prerequisite.id);
      expect(ids.filter((id, index) => ids.indexOf(id) !== index)).toEqual([]);
    }
  });

  it("gives every module after the first at least one prerequisite", () => {
    for (const learningModule of learningModules.slice(1)) {
      expect(getPrerequisites(learningModule.id).length, learningModule.id).toBeGreaterThan(0);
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
