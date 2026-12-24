// Copies the code shown on the Implement pages out of the real source files, so each page
// shows the exact code that runs. A test per course fails if a copy is stale.
//   - `// #region <name>` … `// #endregion` blocks, and
//   - whole top-level functions by name (for shared files that carry no region markers).
// Usage: npm run snippets
import { readFileSync, writeFileSync } from "node:fs";

export function extractRegions(source) {
  const regions = {};
  const pattern = /^\/\/ #region ([\w-]+)\n([\s\S]*?)^\/\/ #endregion$/gm;
  for (const match of source.matchAll(pattern)) regions[match[1]] = match[2].replace(/\n$/, "");
  return regions;
}

/** A top-level function, from its doc comment (if any) to the closing brace in column 0. */
export function extractFunction(source, name) {
  const pattern = new RegExp(`^(?:\\/\\*\\*[^\\n]*\\*\\/\\n)?(?:export )?function ${name}\\([\\s\\S]*?^}$`, "m");
  const match = source.match(pattern);
  if (!match) throw new Error(`Function ${name} not found`);
  return match[0];
}

const COURSES = [
  {
    output: "content/implement/tokenization/code-snippets.generated.ts",
    regions: ["lib/tokenizer-course/basics.ts", "lib/tokenizer-course/bpe.ts", "lib/tokenizer-course/subword.ts"],
    functions: [],
  },
  {
    output: "content/implement/embeddings/code-snippets.generated.ts",
    regions: [
      "lib/embeddings-course/vectors.ts",
      "lib/embeddings-course/matrix.ts",
      "lib/embeddings-course/lookup.ts",
      "lib/embeddings-course/similarity.ts",
      "lib/embeddings-course/train.ts",
      "lib/embeddings-course/pipeline.ts",
      "lib/embeddings-course/candidates.ts",
    ],
    functions: [
      { file: "lib/embeddings/similarity.ts", names: ["validatePair"] },
      { file: "lib/embeddings/vector-math.ts", names: ["assertSameLength", "dot", "norm", "normalize", "oneHot", "vectorTimesMatrix"] },
      { file: "lib/embeddings/lookup.ts", names: ["tokenizeToy"] },
      { file: "lib/embeddings/neighbours.ts", names: ["nearestNeighbours"] },
      { file: "lib/embeddings/training.ts", names: ["evaluate", "embeddingGradient", "trainingStep"] },
      { file: "lib/embeddings/positional.ts", names: ["addPositions"] },
    ],
  },
  {
    output: "content/implement/positional-encoding/code-snippets.generated.ts",
    regions: [
      "lib/positional/vectors.ts",
      "lib/positional/sinusoidal.ts",
      "lib/positional/learned.ts",
      "lib/positional/rope.ts",
      "lib/positional/pipeline.ts",
      "lib/positional-course/candidates.ts",
    ],
    functions: [
      {
        file: "lib/positional/validate.ts",
        names: ["assertDimension", "assertEvenDimension", "assertBase", "assertPosition", "assertSequenceLength", "assertFiniteVector", "assertSameLength"],
      },
    ],
  },
  {
    output: "content/implement/self-attention/code-snippets.generated.ts",
    regions: [
      "lib/attention/types.ts",
      "lib/attention/errors.ts",
      "lib/attention/matrix.ts",
      "lib/attention/projection.ts",
      "lib/attention/scores.ts",
      "lib/attention/softmax.ts",
      "lib/attention/masks.ts",
      "lib/attention/aggregation.ts",
      "lib/attention/scaled-dot-product.ts",
      "lib/attention/self-attention.ts",
      "lib/attention/complexity.ts",
      "lib/attention-course/candidates.ts",
    ],
    functions: [
      { file: "lib/attention/validate.ts", names: ["assertMatrixShape", "assertMatrix", "assertVector", "assertSequenceLength", "assertDimension", "assertEntries", "assertScale"] },
      { file: "lib/attention/masks.ts", names: ["assertMask"] },
      { file: "lib/embeddings/vector-math.ts", names: ["vectorTimesMatrix"] },
    ],
  },
  {
    output: "content/implement/multi-head-attention/code-snippets.generated.ts",
    regions: [
      "lib/attention/multi-head.ts",
      "lib/attention/multi-head-cost.ts",
      "lib/attention/projection.ts",
      "lib/attention/scaled-dot-product.ts",
      "lib/attention/masks.ts",
      "lib/attention/self-attention.ts",
      "lib/attention/softmax.ts",
      "lib/multi-head-course/candidates.ts",
    ],
    functions: [
      { file: "lib/attention/validate.ts", names: ["assertMatrixShape", "assertMatrix", "assertDimension", "assertSequenceLength", "assertEntries"] },
      { file: "lib/positional/rope.ts", names: ["applyRoPE"] },
    ],
  },
  {
    output: "content/implement/transformer-blocks/code-snippets.generated.ts",
    regions: [
      "lib/transformer/activations.ts",
      "lib/transformer/layers.ts",
      "lib/transformer/block.ts",
      "lib/transformer/cost.ts",
      "lib/attention/projection.ts",
      "lib/transformer-course/candidates.ts",
    ],
    functions: [{ file: "lib/attention/validate.ts", names: ["assertMatrix", "assertDimension"] }],
  },
  {
    output: "content/implement/transformer-architectures/code-snippets.generated.ts",
    regions: ["lib/architectures/architectures.ts", "lib/architectures/cost.ts", "lib/architectures-course/candidates.ts"],
    functions: [
      { file: "lib/attention/masks.ts", names: ["createCausalMask", "createPaddingMask", "combineMasks"] },
      { file: "lib/transformer/block.ts", names: ["applyNorm"] },
    ],
  },
  {
    output: "content/implement/llm-inference/code-snippets.generated.ts",
    regions: ["lib/inference/sampling.ts", "lib/inference/kv-cache.ts", "lib/inference/generate.ts", "lib/inference/cost.ts", "lib/transformer/random.ts", "lib/inference-course/candidates.ts"],
    functions: [{ file: "lib/attention/softmax.ts", names: ["softmax"] }],
  },
  {
    output: "content/implement/prompt-fundamentals/code-snippets.generated.ts",
    regions: [
      "lib/prompting/prompt-builder.ts",
      "lib/prompting/prompt-builder.test.ts",
      "lib/prompting/prompt-builder-state.ts",
      "components/experiments/prompt-fundamentals/PromptBuilderLab.tsx",
    ],
    functions: [{ file: "components/implement/shared/CopyButton.tsx", names: ["CopyButton"] }],
  },
  {
    output: "content/implement/messages-and-roles/code-snippets.generated.ts",
    regions: [
      "lib/prompting/messages.ts",
      "lib/prompting/messages.test.ts",
      "lib/prompting/message-builder-state.ts",
      "components/experiments/messages-and-roles/MessageBuilderLab.tsx",
    ],
    functions: [],
  },
  {
    output: "content/implement/prompting-techniques/code-snippets.generated.ts",
    regions: [
      "lib/prompting/demonstrations.ts",
      "lib/prompting/personas.ts",
      "lib/prompting/contrastive.ts",
      "lib/prompting/delimiters.ts",
      "lib/prompting/decomposition.ts",
      "lib/prompting/list-ops.ts",
      "lib/prompting/verify.ts",
      "lib/prompting/techniques-state.ts",
      "lib/prompting/techniques.test.ts",
      "lib/prompting/decision-rules.ts",
      "lib/prompting/reasoning.ts",
      "lib/prompting/async-chain.ts",
      "lib/prompting/mock-model.ts",
      "lib/prompting/async-chain.test.ts",
      "components/experiments/prompting-techniques/ui.tsx",
    ],
    functions: [],
  },
];

for (const course of COURSES) {
  const snippets = {};
  for (const file of course.regions) {
    for (const [name, code] of Object.entries(extractRegions(readFileSync(file, "utf8")))) snippets[name] = { file, code };
  }
  for (const { file, names } of course.functions) {
    const source = readFileSync(file, "utf8");
    for (const name of names) snippets[name] = { file, code: extractFunction(source, name) };
  }
  const body = `// Generated by scripts/generate-code-snippets.mjs. Do not edit; run \`npm run snippets\`.\n\nexport interface CodeSnippet {\n  file: string;\n  code: string;\n}\n\nexport const CODE_SNIPPETS: Readonly<Record<string, CodeSnippet>> = ${JSON.stringify(snippets, null, 2)};\n`;
  writeFileSync(course.output, body);
  console.log(`Wrote ${Object.keys(snippets).length} snippets to ${course.output}`);
}
