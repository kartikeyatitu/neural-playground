import type { TokenizationResult, WordTrace } from "@/lib/tokenization/types";
import { showWhitespace } from "@/lib/tokenization/unicode";
import { Insight, StatList, SubHeading } from "../lab-ui";

interface WordLevelExplorerProps {
  trace: WordTrace;
  result: TokenizationResult;
}

const MAX_ROWS = 60;

/** Word-level lookup: each whole word either has an ID or becomes the unknown token. */
export function WordLevelExplorer({ trace, result }: WordLevelExplorerProps) {
  const found = trace.lookups.filter((lookup) => lookup.id !== null).length;
  const unknown = result.config.unknownToken ?? "[UNK]";

  return (
    <div className="flex flex-col gap-5">
      <StatList
        label="Word lookup summary"
        stats={[
          { label: "Words and marks", value: trace.lookups.length },
          { label: "Found", value: found },
          { label: `Became ${unknown}`, value: trace.lookups.length - found },
          { label: "Vocabulary size", value: result.vocabulary.entries.length },
        ]}
      />

      <div className="flex flex-col gap-2">
        <SubHeading>Vocabulary lookups</SubHeading>
        {trace.lookups.length === 0 ? (
          <p className="text-sm text-muted">Run the lab with some text to see word lookups.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[24rem] text-left text-sm">
              <caption className="sr-only">Each chunk of the lowercased text and its vocabulary lookup</caption>
              <thead className="text-xs text-muted">
                <tr className="border-b border-line">
                  <th scope="col" className="py-2 pr-4 font-medium">Word</th>
                  <th scope="col" className="py-2 pr-4 font-medium">In vocabulary?</th>
                  <th scope="col" className="py-2 font-medium">Token → ID</th>
                </tr>
              </thead>
              <tbody>
                {trace.lookups.slice(0, MAX_ROWS).map((lookup, index) => (
                  <tr key={index} className="border-b border-line/60 last:border-0">
                    <td className="py-1.5 pr-4 font-mono whitespace-pre text-fg">{showWhitespace(lookup.word)}</td>
                    <td className={`py-1.5 pr-4 ${lookup.id === null ? "text-amber-200" : "text-emerald-300"}`}>
                      {lookup.id === null ? "✗ No" : "✓ Yes"}
                    </td>
                    <td className="py-1.5 font-mono text-muted">
                      {lookup.id === null ? `${unknown} → ${result.vocabulary.ids[unknown] ?? "?"}` : `${lookup.word} → ${lookup.id}`}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            {trace.lookups.length > MAX_ROWS && (
              <p className="mt-2 text-xs text-muted">Showing the first {MAX_ROWS} lookups.</p>
            )}
          </div>
        )}
      </div>

      <div className="grid gap-3 md:grid-cols-3">
        <Insight title="Unknown words lose their meaning">
          Every word missing from the list becomes the same {unknown} token, so “tokenization” and “2024” look identical
          to the model. Real word-level vocabularies needed 100,000+ entries and still missed new words.
        </Insight>
        <Insight title="Punctuation and spaces">
          This configuration lowercases the text, drops spaces and makes each punctuation mark its own token. Other
          word-level tokenizers make different choices, for example keeping case.
        </Insight>
        <Insight title="Why subwords won">
          Subword methods (BPE, WordPiece, Unigram) can spell any word from smaller pieces, so they rarely or never
          need an unknown token.
        </Insight>
      </div>
    </div>
  );
}
