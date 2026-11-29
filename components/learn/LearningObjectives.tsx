interface LearningObjectivesProps {
  objectives: readonly string[];
  /** Anchor ID, so a table of contents can link here. */
  id?: string;
}

/** Numbered "By the end of this module you will be able to" card. */
export function LearningObjectives({ objectives, id = "objectives" }: LearningObjectivesProps) {
  return (
    <section id={id} aria-labelledby={`${id}-heading`} className="scroll-mt-24 rounded-2xl bg-surface p-6">
      <h2 id={`${id}-heading`} className="text-lg font-semibold text-fg">
        Learning objectives
      </h2>
      <p className="mt-1 text-sm text-muted">By the end of this module you will be able to:</p>
      <ol className="mt-4 flex flex-col gap-3">
        {objectives.map((objective, index) => (
          <li key={objective} className="flex gap-3 text-base text-fg">
            <span
              aria-hidden="true"
              className="flex size-6 shrink-0 items-center justify-center rounded-md bg-canvas font-mono text-xs text-blue-300"
            >
              {index + 1}
            </span>
            <span>{objective}</span>
          </li>
        ))}
      </ol>
    </section>
  );
}
