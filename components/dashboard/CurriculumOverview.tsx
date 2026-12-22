import Link from "next/link";
import { getCurriculumGroups, moduleHref } from "@/content/module-registry";

const pad = (n: number) => String(n).padStart(2, "0");

/**
 * Dashboard summary of every curriculum group: how many of its modules are built, with a link to
 * the first one. Upcoming groups have no link, because nothing in them exists yet.
 */
export function CurriculumOverview() {
  return (
    <section aria-labelledby="curriculum-heading" className="flex flex-col gap-3">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h2 id="curriculum-heading" className="text-lg font-semibold text-fg">
          Curriculum
        </h2>
        <Link href="/learn" className="rounded text-sm text-blue-300 underline-offset-4 hover:underline focus-visible:outline-2 focus-visible:outline-accent">
          See the full learning path →
        </Link>
      </div>
      <ol className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-5">
        {getCurriculumGroups().map((group) => {
          const first = group.modules[0];
          const available = group.status === "available";
          return (
            <li key={group.id} className={`flex flex-col gap-2 rounded-2xl p-4 ${available ? "bg-surface" : "border border-dashed border-line"}`}>
              <p className="font-mono text-xs text-muted">Phase {pad(group.phase)}</p>
              <h3 className={`font-semibold ${available ? "text-fg" : "text-muted"}`}>{group.title}</h3>
              <p className="text-sm text-muted">{group.summary}</p>
              <p className="mt-auto pt-1 text-xs text-muted">
                {available ? `${group.modules.length} of ${group.total} modules available` : `Upcoming · ${group.total} topics planned`}
              </p>
              {first && (
                <Link
                  href={moduleHref(first.id)}
                  className="rounded text-sm text-blue-300 underline-offset-4 hover:underline focus-visible:outline-2 focus-visible:outline-accent"
                >
                  Start with {first.title}
                  <span className="sr-only"> ({group.title})</span> →
                </Link>
              )}
            </li>
          );
        })}
      </ol>
    </section>
  );
}
