import { LI_EXPLORERS } from "../../../components/experiments/llm-inference/explorers";
import { describeTracedCourse } from "../../../lib/course/traced-course-test-support";
import { LI_COURSE_LESSON_IDS, LI_EXERCISES } from "../../../lib/inference-course/registry";
import { llmInferenceLesson } from "../../lessons/llm-inference";
import { CODE_SNIPPETS } from "./code-snippets.generated";
import { LI_LESSON_CONTENT } from "./course-lessons";
import { LI_LESSON_IDS, LI_PIPELINE } from "./lessons";

describeTracedCourse({
  name: "LLM Inference",
  courseIds: LI_COURSE_LESSON_IDS,
  navigatorIds: LI_LESSON_IDS,
  content: LI_LESSON_CONTENT,
  snippets: CODE_SNIPPETS,
  exercises: LI_EXERCISES,
  regionFiles: ["lib/inference/sampling.ts", "lib/inference/kv-cache.ts", "lib/inference/generate.ts", "lib/inference/cost.ts", "lib/inference-course/candidates.ts"],
  learnPath: "/learn/llm-inference",
  learnSections: llmInferenceLesson.sections.map((s) => s.id),
  experimentPath: "/learn/llm-inference/experiment",
  explorerIds: LI_EXPLORERS.map((e) => e.id),
  pipelineStageIds: LI_PIPELINE.map((s) => s.id),
});
