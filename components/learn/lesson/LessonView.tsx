import { LearningObjectives } from "@/components/learn/LearningObjectives";
import { estimateReadingMinutes } from "@/content/lessons";
import type { Lesson } from "@/content/lessons/types";
import { ModuleNextSteps } from "@/components/learn/ModuleNextSteps";
import { Prerequisites } from "@/components/learn/Prerequisites";
import type { LearningModule } from "@/content/modules";
import { LessonBlock } from "./LessonBlock";
import { LessonSection } from "./LessonSection";
import { TableOfContents, type TocItem } from "./TableOfContents";

interface LessonViewProps {
  learningModule: LearningModule;
  lesson: Lesson;
}

const pad = (n: number) => String(n).padStart(2, "0");

/**
 * The Learn experience for any module with a written lesson:
 * introduction → objectives → numbered sections → summary → what's next.
 * Topic-agnostic: everything specific comes from `learningModule` and `lesson`.
 */
export function LessonView({ learningModule, lesson }: LessonViewProps) {
  const minutes = estimateReadingMinutes(lesson, [learningModule.introduction, ...learningModule.objectives]);

  const tocItems: TocItem[] = [
    { id: "introduction", label: "Introduction" },
    { id: "objectives", label: "Learning objectives" },
    ...lesson.sections.map((section, index) => ({
      id: section.id,
      label: section.title,
      number: pad(index + 1),
    })),
    { id: "summary", label: "Summary" },
  ];

  return (
    <div className="xl:grid xl:grid-cols-[minmax(0,1fr)_13rem] xl:gap-10">
      <article className="flex min-w-0 flex-col gap-12">
        <div className="flex flex-col gap-4">
          <p className="text-sm text-muted">
            About {minutes} min read · {lesson.sections.length} sections
          </p>
          <TableOfContents items={tocItems} variant="disclosure" />
        </div>

        <LessonSection id="introduction" title="Introduction">
          <p className="text-base leading-7 text-muted">{learningModule.introduction}</p>
          <Prerequisites moduleId={learningModule.id} />
        </LessonSection>

        <LearningObjectives objectives={learningModule.objectives} />

        {lesson.sections.map((section, index) => (
          <LessonSection
            key={section.id}
            id={section.id}
            title={section.title}
            number={pad(index + 1)}
            {...(section.objective ? { objective: section.objective } : {})}
          >
            {section.blocks.map((block, blockIndex) => (
              <LessonBlock key={blockIndex} block={block} id={`${section.id}-${blockIndex}`} />
            ))}
          </LessonSection>
        ))}

        <LessonSection id="summary" title="Summary">
          <ul className="flex flex-col gap-3 rounded-2xl bg-surface p-6">
            {lesson.summary.map((point) => (
              <li key={point} className="flex gap-3 text-base leading-7 text-fg">
                <span aria-hidden="true" className="mt-2.5 size-1.5 shrink-0 rounded-full bg-accent" />
                <span>{point}</span>
              </li>
            ))}
          </ul>
          <ModuleNextSteps learningModule={learningModule} />
        </LessonSection>
      </article>

      {/* A plain wrapper: the <nav> inside is already a landmark. */}
      <div className="hidden xl:block">
        <TableOfContents items={tocItems} variant="sidebar" />
      </div>
    </div>
  );
}
