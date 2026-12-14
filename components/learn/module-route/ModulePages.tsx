import type { ComponentType } from "react";
import type { Metadata } from "next";
import { ModulePreview } from "@/components/learn/ModulePreview";
import { LessonView } from "@/components/learn/lesson/LessonView";
import { Callout } from "@/components/learn/lesson/Callout";
import { SectionComingSoon } from "@/components/learn/SectionComingSoon";
import { getLesson } from "@/content/lessons";
import { getExperience, getExperienceStatus } from "@/content/module-registry";
import type { LearningModule } from "@/content/modules";

/**
 * Page bodies and metadata shared by the generic [moduleId] routes and the dedicated module routes.
 * Nothing here imports a module's lab: each dedicated page passes its own component in, so a
 * route only bundles the lab it renders.
 */

export type HandsOnExperience = "experiment" | "implement";

/** Unpublished experiences can be reviewed under `next dev`; production builds never show them. */
const DEVELOPMENT_PREVIEW = process.env.NODE_ENV === "development";

const LABELS: Record<HandsOnExperience, string> = { experiment: "Experiment", implement: "Implement" };

export function learnMetadata(learningModule: LearningModule): Metadata {
  return { title: learningModule.title, description: learningModule.summary };
}

export function experienceMetadata(learningModule: LearningModule, experience: HandsOnExperience): Metadata {
  const { title } = learningModule;
  return { title: `${LABELS[experience]} · ${title}`, description: `${title}: ${getExperience(experience).purpose}` };
}

/** The Learn experience: the full lesson when one is written, otherwise the module overview. */
export function LearnPage({ learningModule }: { learningModule: LearningModule }) {
  const lesson = getLesson(learningModule.id);
  return lesson ? <LessonView learningModule={learningModule} lesson={lesson} /> : <ModulePreview learningModule={learningModule} />;
}

/**
 * An Experiment or Implement page. Whether learners see `Component` is decided by
 * content/modules.ts (availability); without it, or while unpublished, this shows "coming soon".
 */
export function ExperiencePage({
  learningModule,
  experience,
  Component,
}: {
  learningModule: LearningModule;
  experience: HandsOnExperience;
  Component?: ComponentType;
}) {
  if (Component && getExperienceStatus(learningModule.id, experience) === "available") return <Component />;

  if (Component && DEVELOPMENT_PREVIEW) {
    return (
      <div className="flex flex-col gap-6">
        <Callout
          tone="caution"
          title="Development preview"
          text={`This ${LABELS[experience]} experience is not published. Production builds show “coming soon” here until availability.${experience} is enabled in content/modules.ts.`}
        />
        <Component />
      </div>
    );
  }

  return (
    <SectionComingSoon heading={LABELS[experience]}>
      {`${getExperience(experience).upcoming} arrives for ${learningModule.title} in a later milestone.`}
    </SectionComingSoon>
  );
}
