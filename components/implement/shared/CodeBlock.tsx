import { CopyButton } from "./CopyButton";

interface CodeBlockProps {
  code: string;
  /** Shown in the header, e.g. the source file. */
  title: string;
  language: "typescript" | "pseudocode";
}

const isComment = (line: string) => /^\s*(\/\/|\/\*\*|\*)/.test(line);

/** Read-only code with line numbers. Comments are dimmed; long lines scroll sideways. */
export function CodeBlock({ code, title, language }: CodeBlockProps) {
  const lines = code.split("\n");
  return (
    <figure className="flex min-w-0 flex-col overflow-hidden rounded-xl border border-line bg-canvas">
      <figcaption className="flex items-center justify-between gap-2 border-b border-line px-3 py-1.5">
        <span className="truncate font-mono text-xs text-muted">{title}</span>
        <CopyButton text={code} label={`Copy ${language === "pseudocode" ? "pseudocode" : title}`} />
      </figcaption>
      <pre tabIndex={0} aria-label={title} className="overflow-x-auto py-3 text-[13px] leading-6 focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-accent">
        <code className="grid grid-cols-[auto_minmax(0,1fr)] font-mono">
          {lines.map((line, index) => (
            <span key={index} className="contents">
              <span aria-hidden="true" className="pr-4 pl-3 text-right text-muted/50 select-none tabular-nums">
                {index + 1}
              </span>
              <span className={`pr-4 whitespace-pre ${isComment(line) ? "text-muted" : language === "pseudocode" ? "text-blue-200" : "text-fg"}`}>
                {line || " "}
              </span>
            </span>
          ))}
        </code>
      </pre>
    </figure>
  );
}
