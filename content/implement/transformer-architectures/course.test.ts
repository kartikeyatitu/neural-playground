import { TA_EXPLORERS } from "../../../components/experiments/transformer-architectures/explorers";
import { TA_COURSE_LESSON_IDS, TA_EXERCISES } from "../../../lib/architectures-course/registry";
import { describeTracedCourse } from "../../../lib/course/traced-course-test-support";
import { transformerArchitecturesLesson } from "../../lessons/transformer-architectures";
import { CODE_SNIPPETS } from "./code-snippets.generated";
import { TA_LESSON_CONTENT } from "./course-lessons";
import { TA_LESSON_IDS, TA_PIPELINE } from "./lessons";

describeTracedCourse({
  name: "Transformer Architectures",
  courseIds: TA_COURSE_LESSON_IDS,
  navigatorIds: TA_LESSON_IDS,
  content: TA_LESSON_CONTENT,
  snippets: CODE_SNIPPETS,
  exercises: TA_EXERCISES,
  regionFiles: ["lib/architectures/architectures.ts", "lib/architectures/cost.ts", "lib/architectures-course/candidates.ts"],
  learnPath: "/learn/transformer-architectures",
  learnSections: transformerArchitecturesLesson.sections.map((s) => s.id),
  experimentPath: "/learn/transformer-architectures/experiment",
  explorerIds: TA_EXPLORERS.map((e) => e.id),
  pipelineStageIds: TA_PIPELINE.map((s) => s.id),
});
