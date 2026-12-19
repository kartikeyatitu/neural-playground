import { LearningObjectives } from "@/components/learn/LearningObjectives";
import { estimateReadingMinutes } from "@/content/lessons";
import type { Lesson, LessonChapter, LessonSection as LessonSectionData } from "@/content/lessons/types";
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

/** The chapter a section belongs to, if the lesson has chapters. */
function chapterOf(lesson: Lesson, sectionId: string): LessonChapter | undefined {
  return lesson.chapters?.find((chapter) => chapter.sectionIds.includes(sectionId));
}

/** “Chapter 2 · Attention mathematics” */
function chapterTitle(lesson: Lesson, chapter: LessonChapter): string {
  return `Chapter ${(lesson.chapters?.indexOf(chapter) ?? 0) + 1} · ${chapter.title}`;
}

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
    ...lesson.sections.map((section, index) => {
      const chapter = chapterOf(lesson, section.id);
      return {
        id: section.id,
        label: section.title,
        number: pad(index + 1),
        ...(chapter ? { chapter: chapterTitle(lesson, chapter) } : {}),
      };
    }),
    { id: "summary", label: "Summary" },
  ];

  const renderSection = (section: LessonSectionData, index: number, level: 2 | 3) => (
    <LessonSection
      key={section.id}
      id={section.id}
      title={section.title}
      number={pad(index + 1)}
      level={level}
      {...(section.objective ? { objective: section.objective } : {})}
    >
      {section.blocks.map((block, blockIndex) => (
        <LessonBlock key={blockIndex} block={block} id={`${section.id}-${blockIndex}`} />
      ))}
    </LessonSection>
  );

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

        {lesson.chapters
          ? lesson.chapters.map((chapter, chapterIndex) => (
              <section
                key={chapter.title}
                id={`chapter-${chapterIndex + 1}`}
                aria-labelledby={`chapter-${chapterIndex + 1}-heading`}
                className="flex scroll-mt-24 flex-col gap-12"
              >
                <h2
                  id={`chapter-${chapterIndex + 1}-heading`}
                  className="flex flex-col gap-1 border-b border-line pb-3 text-2xl font-semibold tracking-tight text-fg sm:text-3xl"
                >
                  <span className="font-mono text-xs font-normal tracking-wider text-blue-300 uppercase">Chapter {chapterIndex + 1}</span>
                  <span className="sr-only">: </span>
                  {chapter.title}
                </h2>
                {chapter.sectionIds.map((sectionId) => {
                  const index = lesson.sections.findIndex((section) => section.id === sectionId);
                  const section = lesson.sections[index];
                  return section ? renderSection(section, index, 3) : null;
                })}
              </section>
            ))
          : lesson.sections.map((section, index) => renderSection(section, index, 2))}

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
