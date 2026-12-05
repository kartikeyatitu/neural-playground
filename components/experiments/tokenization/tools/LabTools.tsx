import { useState, type KeyboardEvent } from "react";
import type { AlgorithmId, BpeMode, TokenizationResult } from "@/lib/tokenization/types";
import { Panel } from "../Panel";
import { ByteExplorer } from "./ByteExplorer";
import { TokenEfficiency } from "./TokenEfficiency";
import { VocabularyExplorer } from "./VocabularyExplorer";

type ToolId = "bytes" | "vocabulary" | "compare";

const TOOLS: readonly { id: ToolId; label: string }[] = [
  { id: "bytes", label: "Characters & bytes" },
  { id: "vocabulary", label: "Vocabulary" },
  { id: "compare", label: "Compare tokenizers" },
];

interface LabToolsProps {
  result: TokenizationResult;
  onExplore: (algorithm: AlgorithmId, mode: BpeMode) => void;
}

/** Tabs following the WAI-ARIA tabs pattern: arrow keys, Home and End move between tabs. */
export function LabTools({ result, onExplore }: LabToolsProps) {
  const [active, setActive] = useState<ToolId>("bytes");

  const handleKeyDown = (event: KeyboardEvent<HTMLButtonElement>, index: number) => {
    const last = TOOLS.length - 1;
    const targets: Record<string, number> = {
      ArrowRight: index === last ? 0 : index + 1,
      ArrowLeft: index === 0 ? last : index - 1,
      Home: 0,
      End: last,
    };
    const target = targets[event.key];
    const tool = target === undefined ? undefined : TOOLS[target];
    if (!tool) return;
    event.preventDefault();
    setActive(tool.id);
    document.getElementById(`lab-tool-tab-${tool.id}`)?.focus();
  };

  return (
    <Panel title="Explore further" headingId="lab-tools-heading">
      <div role="tablist" aria-label="Lab tools" className="-mb-px flex gap-1 overflow-x-auto border-b border-line">
        {TOOLS.map((tool, index) => {
          const selected = tool.id === active;
          return (
            <button
              key={tool.id}
              id={`lab-tool-tab-${tool.id}`}
              type="button"
              role="tab"
              aria-selected={selected}
              aria-controls={`lab-tool-panel-${tool.id}`}
              tabIndex={selected ? 0 : -1}
              onClick={() => setActive(tool.id)}
              onKeyDown={(event) => handleKeyDown(event, index)}
              className={`shrink-0 border-b-2 px-3 py-2.5 text-sm font-medium focus-visible:rounded-t-lg focus-visible:outline-2 focus-visible:outline-accent ${
                selected ? "border-accent text-fg" : "border-transparent text-muted hover:text-fg"
              }`}
            >
              {tool.label}
            </button>
          );
        })}
      </div>
      <div
        role="tabpanel"
        id={`lab-tool-panel-${active}`}
        aria-labelledby={`lab-tool-tab-${active}`}
        tabIndex={0}
        className="rounded-lg focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-accent"
      >
        {active === "bytes" && <ByteExplorer text={result.input} />}
        {active === "vocabulary" && <VocabularyExplorer result={result} />}
        {active === "compare" && (
          <TokenEfficiency text={result.input} currentConfigId={result.config.id} onExplore={onExplore} />
        )}
      </div>
    </Panel>
  );
}
