import type { LearningModule } from "@/content/modules";

interface ModuleHeaderProps {
  module: Pick<LearningModule, "order" | "title" | "summary">;
  total: number;
}

/** Module title block shared by every section page. Holds the page's only <h1>. */
export function ModuleHeader({ module, total }: ModuleHeaderProps) {
  return (
    <header className="flex flex-col gap-3">
      <p className="font-mono text-sm text-blue-300">
        Module {String(module.order).padStart(2, "0")}
        <span className="text-muted"> of {String(total).padStart(2, "0")}</span>
      </p>
      <h1 className="text-3xl font-semibold tracking-tight text-fg sm:text-4xl">{module.title}</h1>
      <p className="max-w-2xl text-base text-muted sm:text-lg">{module.summary}</p>
    </header>
  );
}
