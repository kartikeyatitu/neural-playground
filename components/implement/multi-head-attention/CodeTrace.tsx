"use client";

import { useEffect, useRef } from "react";
import { GroupedTensor, MathText, PlayerControls, Scroll, usePlayer } from "@/components/multi-head/ui";
import { headStyle } from "@/components/multi-head/palette";
import type { TraceStep } from "@/content/implement/multi-head-attention/course-lessons";

/**
 * “Watch the code run”: the real source of a function with the line that is running highlighted,
 * beside the matrices, slices and values that line touches at that step. Steps come from
 * content/implement/multi-head-attention/course-lessons.ts, computed by lib/attention; nothing here
 * calculates. Play, Back, Step and Reset work with the keyboard; reduced motion skips transitions.
 */
export function CodeTrace({ caption, file, code, steps }: { caption: string; file: string; code: string; steps: readonly TraceStep[] }) {
  const player = usePlayer(steps.length, 1800);
  const step = steps[player.step] ?? steps[0];
  const lines = code.split("\n");
  const active = step ? lines.findIndex((line) => line.includes(step.line)) : -1;
  const activeRef = useRef<HTMLSpanElement>(null);
  const codeRef = useRef<HTMLPreElement>(null);

  // Keep the running line in view inside the code panel (the page itself does not scroll).
  useEffect(() => {
    const pre = codeRef.current;
    const line = activeRef.current;
    if (!pre || !line) return;
    // Positions relative to the scrolling panel; the line-number cell is a real box (the row wrapper is display: contents).
    const top = line.getBoundingClientRect().top - pre.getBoundingClientRect().top + pre.scrollTop - pre.clientHeight / 3;
    pre.scrollTo({ top: Math.max(0, top) });
  }, [active]);

  if (!step) return null;
  return (
    <figure className="flex min-w-0 flex-col gap-3 rounded-2xl border border-line bg-canvas/40 p-4">
      <figcaption className="text-sm font-medium text-fg">
        <MathText text={caption} />
      </figcaption>
      <PlayerControls player={player} label="Code trace" stepLabel={step.title} />
      <div className="flex min-w-0 flex-col gap-4">
        <div className="flex min-w-0 flex-col overflow-hidden rounded-xl border border-line bg-canvas">
          <p className="border-b border-line px-3 py-1.5 font-mono text-xs text-muted">{file}</p>
          <pre ref={codeRef} tabIndex={0} aria-label={`${file}, line ${active + 1} running`} className="relative max-h-64 overflow-auto py-2 text-[12.5px] leading-6 focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-accent">
            <code className="grid grid-cols-[auto_minmax(0,1fr)] font-mono">
              {lines.map((line, index) => {
                const isActive = index === active;
                return (
                  <span key={index} className="contents">
                    <span ref={isActive ? activeRef : undefined} aria-hidden="true" className={`pr-3 pl-3 text-right select-none tabular-nums ${isActive ? "bg-accent/25 text-fg" : "text-muted/50"}`}>
                      {isActive ? "▶" : index + 1}
                    </span>
                    <span className={`pr-4 whitespace-pre ${isActive ? "bg-accent/25 text-fg" : /^\s*(\/\/|\/\*\*|\*)/.test(line) ? "text-muted" : "text-fg/80"}`}>{line || " "}</span>
                  </span>
                );
              })}
            </code>
          </pre>
        </div>
        <div className="flex min-w-0 flex-col gap-3" aria-live="polite">
          <p className="text-sm leading-6 text-muted">
            <MathText text={step.note} />
          </p>
          {step.values && step.values.length > 0 && (
            <dl className="flex flex-wrap gap-2">
              {step.values.map((value) => (
                <div key={value.label} className="flex gap-1.5 rounded-lg border border-line bg-canvas px-2 py-1 font-mono text-xs">
                  <dt className="text-muted">{value.label}</dt>
                  <dd className="text-fg">{value.value}</dd>
                </div>
              ))}
            </dl>
          )}
          {step.tensors.length > 0 && (
            <Scroll label="Data at this step">
              <div className="flex w-max items-start gap-4 py-1">
                {step.tensors.map((t, i) => (
                  <GroupedTensor
                    key={`${t.tensor.name}-${i}`}
                    tensor={t.tensor}
                    {...(t.groupWidth !== undefined ? { groupWidth: t.groupWidth } : {})}
                    {...(t.headOffset !== undefined ? { headOffset: t.headOffset, nameClass: headStyle(t.headOffset).text } : {})}
                    {...(t.focusHead !== undefined ? { focusHead: t.focusHead } : {})}
                    {...(t.highlightRow !== undefined ? { highlightRow: t.highlightRow } : {})}
                    {...(t.highlightColumn !== undefined ? { highlightColumn: t.highlightColumn } : {})}
                    {...(t.highlightCell !== undefined ? { highlightCell: t.highlightCell } : {})}
                  />
                ))}
              </div>
            </Scroll>
          )}
        </div>
      </div>
    </figure>
  );
}
