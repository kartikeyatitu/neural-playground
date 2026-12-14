"use client";

import { useEffect, useMemo, useReducer } from "react";
import { bpeModel, tokenize } from "@/lib/tokenization/lab";
import type { AlgorithmId, BpeMode, TokenizationResult } from "@/lib/tokenization/types";
import { AlgorithmSelector } from "./AlgorithmSelector";
import { InputWorkspace } from "./InputWorkspace";
import { Badge, Panel } from "./Panel";
import { PipelineExplorer } from "./PipelineExplorer";
import { TokenInspector } from "./TokenInspector";
import { TokenOutput } from "./TokenOutput";
import { BpeExplorer } from "./explorers/BpeExplorer";
import { CharacterExplorer } from "./explorers/CharacterExplorer";
import { UnigramExplorer } from "./explorers/UnigramExplorer";
import { WordLevelExplorer } from "./explorers/WordLevelExplorer";
import { WordPieceExplorer } from "./explorers/WordPieceExplorer";
import { INITIAL_LAB_STATE, labReducer, type LabAction, type LabState } from "./lab-state";
import { LabTools } from "./tools/LabTools";

const PLAY_INTERVAL_MS = 1000;

const WORKSPACE_TITLES: Record<AlgorithmId, { title: string; description: string }> = {
  bpe: { title: "BPE merge explorer", description: "Step through every merge applied to your text." },
  wordpiece: { title: "WordPiece longest-match explorer", description: "See every vocabulary lookup for a word." },
  unigram: { title: "Unigram lattice explorer", description: "Compare every way to split a word, and its score." },
  word: { title: "Word lookup explorer", description: "Each whole word is looked up in a fixed list." },
  character: { title: "Character explorer", description: "One token per character, and what that costs." },
};

function AlgorithmWorkspace({
  result,
  state,
  dispatch,
}: {
  result: TokenizationResult;
  state: LabState;
  dispatch: (action: LabAction) => void;
}) {
  const { trace } = result;
  const focusChunk = (index: number) => dispatch({ type: "focusChunk", index });

  switch (trace.kind) {
    case "bpe": {
      const total = trace.steps.length;
      return (
        <BpeExplorer
          trace={trace}
          model={bpeModel(trace.mode)}
          step={Math.min(state.bpeStep, total)}
          playing={state.playing}
          onStep={(target) => dispatch({ type: "bpeStep", target, total })}
          onPlay={() => dispatch({ type: "play", total })}
          onPause={() => dispatch({ type: "pause" })}
        />
      );
    }
    case "wordpiece":
      return (
        <WordPieceExplorer
          trace={trace}
          focus={state.focusChunk}
          onFocus={focusChunk}
          unknownToken={result.config.unknownToken ?? "[UNK]"}
        />
      );
    case "unigram":
      return <UnigramExplorer trace={trace} focus={state.focusChunk} onFocus={focusChunk} />;
    case "word":
      return <WordLevelExplorer trace={trace} result={result} />;
    case "character":
      return <CharacterExplorer result={result} />;
  }
}

/**
 * The Tokenization Visual Lab: the only Client Component boundary for the experiment.
 * State lives in a pure reducer (lab-state.ts); tokenization runs in lib/tokenization and is
 * recomputed only when the text, algorithm or BPE mode changes.
 */
export function TokenizationLab() {
  const [state, dispatch] = useReducer(labReducer, INITIAL_LAB_STATE);
  const result = useMemo(
    () => tokenize(state.text, state.algorithm, state.bpeMode),
    [state.text, state.algorithm, state.bpeMode],
  );
  const bpeTotal = result.trace.kind === "bpe" ? result.trace.steps.length : 0;

  // Play advances one merge per interval; the reducer stops at the last step.
  useEffect(() => {
    if (!state.playing) return;
    const timer = window.setInterval(() => dispatch({ type: "tick", total: bpeTotal }), PLAY_INTERVAL_MS);
    return () => window.clearInterval(timer);
  }, [state.playing, bpeTotal]);

  const workspace = WORKSPACE_TITLES[state.algorithm];
  const explore = (algorithm: AlgorithmId, mode: BpeMode) => {
    dispatch({ type: "selectAlgorithm", algorithm });
    if (algorithm === "bpe") dispatch({ type: "setBpeMode", mode });
  };

  return (
    <div className="flex flex-col gap-6">
      <div className="grid gap-6 xl:grid-cols-2 xl:items-start">
        <InputWorkspace
          draft={state.draft}
          text={state.text}
          onEdit={(text) => dispatch({ type: "edit", text })}
          onRun={() => dispatch({ type: "run" })}
          onLoadPreset={(text) => dispatch({ type: "loadPreset", text })}
          onClear={() => dispatch({ type: "clear" })}
          onReset={() => dispatch({ type: "reset" })}
          lastRun={{ algorithm: result.config.label, tokens: result.tokens.length, unknown: result.unknownCount }}
          resultsHeadingId="lab-tokens-heading"
        />
        <AlgorithmSelector
          algorithm={state.algorithm}
          bpeMode={state.bpeMode}
          onSelectAlgorithm={(algorithm) => dispatch({ type: "selectAlgorithm", algorithm })}
          onSelectBpeMode={(mode) => dispatch({ type: "setBpeMode", mode })}
        />
      </div>

      <PipelineExplorer result={result} stage={state.stage} onSelectStage={(stage) => dispatch({ type: "selectStage", stage })} />

      <div className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_minmax(0,24rem)] xl:items-start">
        <TokenOutput
          result={result}
          selectedIndex={state.selectedToken}
          onSelect={(index) =>
            dispatch({ type: "selectToken", index, chunkIndex: result.tokens[index]?.chunkIndex ?? 0 })
          }
        />
        <div className="xl:sticky xl:top-20">
          <TokenInspector
            result={result}
            index={state.selectedToken}
            onClear={() => dispatch({ type: "clearSelection" })}
          />
        </div>
      </div>

      <Panel
        title={workspace.title}
        headingId="lab-workspace-heading"
        description={workspace.description}
        aside={<Badge>{result.config.label}</Badge>}
      >
        <AlgorithmWorkspace result={result} state={state} dispatch={dispatch} />
      </Panel>

      <LabTools result={result} onExplore={explore} />
    </div>
  );
}
