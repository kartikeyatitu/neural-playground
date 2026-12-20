import { TB_EXPLORERS } from "../../../components/experiments/transformer-blocks/explorers";
import { describeTracedCourse } from "../../../lib/course/traced-course-test-support";
import { TB_COURSE_LESSON_IDS, TB_EXERCISES } from "../../../lib/transformer-course/registry";
import { transformerBlocksLesson } from "../../lessons/transformer-blocks";
import { CODE_SNIPPETS } from "./code-snippets.generated";
import { TB_LESSON_CONTENT } from "./course-lessons";
import { TB_LESSON_IDS, TB_PIPELINE } from "./lessons";

describeTracedCourse({
  name: "Transformer Blocks",
  courseIds: TB_COURSE_LESSON_IDS,
  navigatorIds: TB_LESSON_IDS,
  content: TB_LESSON_CONTENT,
  snippets: CODE_SNIPPETS,
  exercises: TB_EXERCISES,
  regionFiles: ["lib/transformer/activations.ts", "lib/transformer/layers.ts", "lib/transformer/block.ts", "lib/transformer/cost.ts", "lib/transformer-course/candidates.ts"],
  learnPath: "/learn/transformer-blocks",
  learnSections: transformerBlocksLesson.sections.map((s) => s.id),
  experimentPath: "/learn/transformer-blocks/experiment",
  explorerIds: TB_EXPLORERS.map((e) => e.id),
  pipelineStageIds: TB_PIPELINE.map((s) => s.id),
});
