import { InfoIcon } from "@/components/ui/icons";
import { RichText } from "./RichText";

interface CalloutProps {
  tone: "note" | "caution";
  title: string;
  text: string;
}

const TONES = {
  note: { border: "border-accent", icon: "text-blue-300", label: "Note" },
  caution: { border: "border-amber-400", icon: "text-amber-300", label: "Caution" },
} as const;

/**
 * Highlighted note within a lesson: a clarification ("note") or a common pitfall ("caution").
 * Uses role="note" rather than <aside>: an <aside> inside <main> would add a
 * "complementary" landmark for every callout.
 */
export function Callout({ tone, title, text }: CalloutProps) {
  const style = TONES[tone];
  return (
    <div
      role="note"
      aria-label={`${style.label}: ${title}`}
      className={`flex gap-3 rounded-r-xl border-l-2 bg-surface/60 px-4 py-3 ${style.border}`}
    >
      <InfoIcon className={`mt-0.5 size-5 shrink-0 ${style.icon}`} />
      <div className="flex flex-col gap-1">
        <p className="font-medium text-fg">{title}</p>
        <p className="text-sm leading-6 text-muted">
          <RichText text={text} />
        </p>
      </div>
    </div>
  );
}
