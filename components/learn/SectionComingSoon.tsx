import { InfoIcon } from "@/components/ui/icons";

interface SectionComingSoonProps {
  heading: string;
  children: string;
}

/** Honest placeholder for a module section whose content has not shipped yet. */
export function SectionComingSoon({ heading, children }: SectionComingSoonProps) {
  return (
    <section aria-labelledby="section-heading" className="rounded-2xl bg-surface p-6">
      <h2 id="section-heading" className="text-lg font-semibold text-fg">
        {heading}
      </h2>
      <p className="mt-3 flex items-start gap-2 text-sm text-muted">
        <InfoIcon className="mt-px size-4 shrink-0" />
        <span>{children}</span>
      </p>
    </section>
  );
}
