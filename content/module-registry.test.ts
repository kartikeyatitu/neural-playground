import { describe, expect, it } from "vitest";
import {
  MODULE_EXPERIENCES,
  getAdjacentModules,
  getExperience,
  getExperienceStatus,
  getModule,
  getPrerequisites,
  isHrefAvailable,
  isModuleId,
  moduleHref,
} from "./module-registry";
import { getLesson } from "./lessons";
import { MODULE_IDS, learningModules } from "./modules";

describe("learning module catalogue", () => {
  it("has the eleven modules in learning-path order: eight LLM Fundamentals, then three Prompt Engineering", () => {
    expect(learningModules.map((m) => m.id)).toEqual([...MODULE_IDS]);
    expect(learningModules).toHaveLength(11);
    expect(learningModules.map((m) => m.order)).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
    expect(learningModules.map((m) => m.groupOrder)).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3]);
    expect(learningModules.slice(8).map((m) => [m.id, m.group])).toEqual([
      ["prompt-fundamentals", "prompt-engineering"],
      ["messages-and-roles", "prompt-engineering"],
      ["prompting-techniques", "prompt-engineering"],
    ]);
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

  it("reports all three Embeddings experiences as available", () => {
    for (const experience of ["learn", "experiment", "implement"] as const) {
      expect(getExperienceStatus("embeddings", experience)).toBe("available");
    }
  });

  it("reports all three Positional Encoding experiences as available", () => {
    expect(getExperienceStatus("positional-encoding", "learn")).toBe("available");
    expect(getExperienceStatus("positional-encoding", "experiment")).toBe("available");
    expect(getExperienceStatus("positional-encoding", "implement")).toBe("available");
  });

  it("reports all three Self-Attention experiences as available", () => {
    expect(getExperienceStatus("self-attention", "learn")).toBe("available");
    expect(getExperienceStatus("self-attention", "experiment")).toBe("available");
    expect(getExperienceStatus("self-attention", "implement")).toBe("available");
  });

  it("reports all three Multi-Head Attention experiences as available", () => {
    expect(getExperienceStatus("multi-head-attention", "learn")).toBe("available");
    expect(getExperienceStatus("multi-head-attention", "experiment")).toBe("available");
    expect(getExperienceStatus("multi-head-attention", "implement")).toBe("available");
  });

  it("reports all three Transformer Blocks experiences as available", () => {
    for (const experience of ["learn", "experiment", "implement"] as const) expect(getExperienceStatus("transformer-blocks", experience)).toBe("available");
  });

  it("reports all three Transformer Architectures experiences as available", () => {
    for (const experience of ["learn", "experiment", "implement"] as const) expect(getExperienceStatus("transformer-architectures", experience)).toBe("available");
  });

  it("reports all three LLM Inference experiences as available", () => {
    for (const experience of ["learn", "experiment", "implement"] as const) expect(getExperienceStatus("llm-inference", experience)).toBe("available");
  });

  it("reports an overview, not a full lesson, for modules without one", () => {
    const started = ["tokenization", "embeddings", "positional-encoding", "self-attention", "multi-head-attention", "transformer-blocks", "transformer-architectures", "llm-inference", "prompt-fundamentals", "messages-and-roles", "prompting-techniques"];
    for (const id of MODULE_IDS.filter((id) => !started.includes(id))) {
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

  it("continues across curriculum groups and has no next module at the end of the path", () => {
    expect(getAdjacentModules("prompt-fundamentals").previous?.id).toBe("llm-inference");
    expect(getAdjacentModules("messages-and-roles").next?.id).toBe("prompting-techniques");
    const { previous, next } = getAdjacentModules("prompting-techniques");
    expect(previous?.id).toBe("messages-and-roles");
    expect(next).toBeUndefined();
  });
});

describe("isHrefAvailable", () => {
  it("follows each experience's availability, with or without a hash", () => {
    for (const learningModule of learningModules) {
      for (const experience of MODULE_EXPERIENCES) {
        const href = moduleHref(learningModule.id, experience.id);
        const expected = experience.id === "learn" || getExperienceStatus(learningModule.id, experience.id) === "available";
        expect(isHrefAvailable(href), href).toBe(expected);
        expect(isHrefAvailable(`${href}#section`), `${href}#section`).toBe(expected);
      }
    }
  });

  it("treats unknown modules and experiences as unavailable", () => {
    expect(isHrefAvailable("/learn/not-a-module/experiment")).toBe(false);
    expect(isHrefAvailable("/learn/embeddings/playground")).toBe(false);
    expect(isHrefAvailable("/learn/__proto__")).toBe(false);
  });

  it("leaves links outside /learn/<module> alone", () => {
    expect(isHrefAvailable("/learn")).toBe(true);
    expect(isHrefAvailable("https://arxiv.org/abs/1706.03762")).toBe(true);
    expect(isHrefAvailable("#section")).toBe(true);
  });
});
