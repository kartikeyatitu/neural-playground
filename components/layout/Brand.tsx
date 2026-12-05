import { BrainCircuitIcon } from "@/components/ui/icons";

/** Product mark, name and descriptor. Shown in the header and at the top of the mobile drawer. */
export function Brand() {
  return (
    <div className="flex min-w-0 items-center gap-2.5 sm:gap-3">
      <span className="flex size-9 shrink-0 items-center justify-center rounded-xl bg-accent text-white">
        <BrainCircuitIcon className="size-5" />
      </span>
      <div className="min-w-0 leading-tight">
        <p className="truncate text-sm font-semibold text-fg uppercase sm:text-base sm:tracking-wide">
          Neural Playground
        </p>
        <p className="hidden truncate text-xs text-muted sm:block">LLM Learning Workspace</p>
      </div>
    </div>
  );
}
