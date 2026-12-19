import type { ReactNode } from "react";

interface FigureProps {
  caption: string;
  /** Sets the caption's id, for regions inside the figure that are labelled by it. */
  captionId?: string;
  note?: string;
  children: ReactNode;
}

/** The card every attention figure sits in: caption, content, optional note. */
export function Figure({ caption, captionId, note, children }: FigureProps) {
  return (
    <figure className="flex min-w-0 flex-col gap-4 rounded-2xl bg-surface p-4 sm:p-6">
      <figcaption id={captionId} className="font-medium text-fg">
        {caption}
      </figcaption>
      {children}
      {note && <p className="border-t border-line pt-3 text-xs leading-5 text-muted">{note}</p>}
    </figure>
  );
}
