import type { FormulaSymbol } from "@/content/lessons/types";
import { RichText } from "./RichText";

interface FormulaBlockProps {
  caption: string;
  expression: string;
  where: readonly FormulaSymbol[];
}

/**
 * A formula in plain Unicode, followed by a definition of every symbol in it.
 * Plain text keeps it readable by screen readers and copyable, with no math library.
 */
export function FormulaBlock({ caption, expression, where }: FormulaBlockProps) {
  return (
    <figure className="flex flex-col gap-4 rounded-2xl bg-surface p-5 sm:p-6">
      <figcaption className="font-medium text-fg">{caption}</figcaption>
      <p className="rounded-xl bg-canvas px-4 py-3 font-mono text-[13px] leading-6 break-words whitespace-pre-wrap text-blue-300 sm:text-lg sm:leading-7">
        {expression}
      </p>
      <div className="flex flex-col gap-2">
        <p className="text-xs font-medium tracking-wide text-muted uppercase">where</p>
        <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-1.5 text-sm leading-6">
          {where.map((item) => (
            <div key={item.symbol} className="contents">
              <dt className="font-mono text-fg">{item.symbol}</dt>
              <dd className="text-muted">
                <RichText text={item.meaning} />
              </dd>
            </div>
          ))}
        </dl>
      </div>
    </figure>
  );
}
