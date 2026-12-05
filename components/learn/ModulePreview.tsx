import { InfoIcon } from "@/components/ui/icons";
import type { LearningModule } from "@/content/modules";
import { LearningObjectives } from "./LearningObjectives";

/** Learn page for a module whose full lesson hasn't been written yet: introduction and objectives. */
export function ModulePreview({ learningModule }: { learningModule: LearningModule }) {
  return (
    <div className="flex flex-col gap-6">
      <section aria-labelledby="introduction-heading" className="flex flex-col gap-3">
        <h2 id="introduction-heading" className="text-lg font-semibold text-fg">
          Introduction
        </h2>
        <p className="max-w-3xl text-base leading-7 text-muted">{learningModule.introduction}</p>
      </section>

      <LearningObjectives objectives={learningModule.objectives} />

      <p className="flex items-start gap-2 text-sm text-muted">
        <InfoIcon className="mt-px size-4 shrink-0" />
        <span>The full lesson for this module arrives in an upcoming milestone.</span>
      </p>
    </div>
  );
}
