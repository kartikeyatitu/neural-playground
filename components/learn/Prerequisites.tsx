import Link from "next/link";
import { getPrerequisites, moduleHref } from "@/content/module-registry";
import type { ModuleId } from "@/content/modules";

/** "Before you start": links to the modules this one builds on, from content/modules.ts. */
export function Prerequisites({ moduleId }: { moduleId: ModuleId }) {
  const prerequisites = getPrerequisites(moduleId);

  return (
    <p className="text-sm leading-6 text-muted">
      <span className="font-medium text-fg">Before you start: </span>
      {prerequisites.length === 0 ? (
        "no prerequisites. This is the first module of the path."
      ) : (
        <>
          finish{" "}
          {prerequisites.map((module, index) => (
            <span key={module.id}>
              {index > 0 && (index === prerequisites.length - 1 ? " and " : ", ")}
              <Link
                href={moduleHref(module.id)}
                className="rounded text-blue-300 underline-offset-4 hover:underline focus-visible:outline-2 focus-visible:outline-accent"
              >
                {String(module.order).padStart(2, "0")} {module.title}
              </Link>
            </span>
          ))}{" "}
          first.
        </>
      )}
    </p>
  );
}
