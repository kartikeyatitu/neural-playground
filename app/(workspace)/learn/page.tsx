import type { Metadata } from "next";
import { ModuleCard } from "@/components/dashboard/ModuleCard";
import { CurriculumMap } from "@/components/learn/CurriculumMap";
import { moduleHref } from "@/content/module-registry";
import { learningModules } from "@/content/modules";

export const metadata: Metadata = {
  title: "Learn",
  description: "All eight modules of the Neural Playground learning path.",
};

/** /learn: the full learning path, one card per module. */
export default function LearnPage() {
  return (
    <div className="mx-auto flex w-full max-w-6xl flex-col gap-8 px-4 py-8 sm:px-6 sm:py-10 lg:px-10">
      <header className="flex flex-col gap-3">
        <h1 className="text-3xl font-semibold tracking-tight text-fg sm:text-4xl">
          Learning path
        </h1>
        <p className="max-w-2xl text-base text-muted sm:text-lg">
          Eight modules, from turning text into tokens to generating text with a trained
          model. Each one builds on the last.
        </p>
      </header>

      <section aria-labelledby="modules-heading">
        <h2 id="modules-heading" className="sr-only">
          Modules
        </h2>
        <ol className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
          {learningModules.map((module) => (
            <li key={module.id} className="flex">
              <ModuleCard
                eyebrow={`Module ${String(module.order).padStart(2, "0")}`}
                title={module.title}
                description={module.summary}
                href={moduleHref(module.id)}
              />
            </li>
          ))}
        </ol>
      </section>

      <CurriculumMap />
    </div>
  );
}
