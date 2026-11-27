import { InfoIcon } from "@/components/ui/icons";

interface LearningProgressProps {
  completed: number;
  total: number;
}

/** Learning path summary. Purely presentational: the numbers come from the caller. */
export function LearningProgress({ completed, total }: LearningProgressProps) {
  const percent = total > 0 ? Math.round((completed / total) * 100) : 0;

  return (
    <section aria-labelledby="progress-heading" className="rounded-2xl bg-surface p-6">
      <h2
        id="progress-heading"
        className="text-sm font-medium tracking-wider text-blue-300 uppercase"
      >
        Your learning path
      </h2>

      <div className="mt-3 flex flex-wrap items-end justify-between gap-x-6 gap-y-2">
        <p className="text-muted">
          <span className="text-4xl font-semibold tracking-tight text-fg tabular-nums">
            {completed}
          </span>{" "}
          <span className="text-base">
            of <span className="font-medium text-fg tabular-nums">{total}</span> modules
            completed
          </span>
        </p>
        <p className="text-4xl font-semibold tracking-tight text-fg tabular-nums">
          {percent}%
        </p>
      </div>

      <div
        role="progressbar"
        aria-label="Learning progress"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={percent}
        aria-valuetext={`${percent}%, ${completed} of ${total} modules completed`}
        className="mt-4 h-2 overflow-hidden rounded-full bg-line"
      >
        <div className="h-full rounded-full bg-accent" style={{ width: `${percent}%` }} />
      </div>

      <p className="mt-4 flex items-start gap-2 text-sm text-muted">
        <InfoIcon className="mt-px size-4 shrink-0" />
        <span>
          Progress tracking is not implemented yet. Completed modules won&apos;t be saved
          until it is.
        </span>
      </p>
    </section>
  );
}
