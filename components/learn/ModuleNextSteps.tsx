import Link from "next/link";
import { MODULE_EXPERIENCES, getExperienceStatus, moduleHref } from "@/content/module-registry";
import type { LearningModule } from "@/content/modules";

/**
 * The module's other experiences after Learn: a link for each one that exists, and an
 * honest "coming later" line for the rest. Status and wording come from the module registry.
 */
export function ModuleNextSteps({ learningModule }: { learningModule: LearningModule }) {
  const steps = MODULE_EXPERIENCES.filter((experience) => experience.id !== "learn").map((experience) => ({
    ...experience,
    status: getExperienceStatus(learningModule.id, experience.id),
  }));
  const available = steps.filter((step) => step.status === "available");
  const upcoming = steps.filter((step) => step.status !== "available");

  return (
    <div className="flex flex-col gap-3">
      {available.length > 0 && (
        <ul className="grid gap-3 sm:grid-cols-2">
          {available.map((step) => (
            <li key={step.id}>
              <Link
                href={moduleHref(learningModule.id, step.id)}
                className="flex h-full flex-col gap-1 rounded-2xl border border-line bg-surface p-5 hover:border-accent focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
              >
                <span className="text-sm font-medium text-blue-300">Next: {step.label} →</span>
                <span className="text-sm leading-6 text-muted">{step.purpose}</span>
              </Link>
            </li>
          ))}
        </ul>
      )}
      {upcoming.length > 0 && (
        <p className="text-sm leading-6 text-muted">
          <span className="font-medium text-fg">Coming later for {learningModule.title}:</span>{" "}
          {upcoming.map((step) => step.label).join(" and ")}.
        </p>
      )}
    </div>
  );
}
