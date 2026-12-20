import { describe, expect, it } from "vitest";
import { CONFIG, EMBEDDINGS, EXAMPLE_SOURCE, EXAMPLE_SOURCE_REAL, EXAMPLE_TARGET, MODEL, buildModel, ids } from "../../content/transformer-architectures/model-data";
import { linearProjection } from "../attention/projection";
import { scaledDotProductAttention } from "../attention/scaled-dot-product";
import { splitHeads } from "../attention/multi-head";
import { problemOf } from "../attention/test-support";
import { createPositionalEncodingMatrix } from "../positional/sinusoidal";
import { crossAttention, crossMask, decoderLayer, decoderMask, decoderOnlyForward, embedTokens, encoderDecoderForward, encoderForward, encoderMask, vocabularyProjection } from "./architectures";
import { architectureParameterCount } from "./cost";

const SRC = ids(EXAMPLE_SOURCE);
const TGT = ids(EXAMPLE_TARGET);
const closeRows = (a: readonly (readonly number[])[], b: readonly (readonly number[])[]) => a.forEach((row, i) => row.forEach((v, j) => expect(v).toBeCloseTo(b[i]?.[j] ?? Number.NaN, 12)));

describe("masks", () => {
  it("encoder: bidirectional over real tokens; decoder: causal; cross: target × real source", () => {
    expect(encoderMask([true, true, false])).toEqual([[true, true, false], [true, true, false], [true, true, false]]);
    expect(decoderMask([true, true, true])).toEqual([[true, false, false], [true, true, false], [true, true, true]]);
    expect(crossMask(2, [true, false, true])).toEqual([[true, false, true], [true, false, true]]);
  });
});

describe("embeddings and the vocabulary head", () => {
  it("looks up rows and adds sinusoidal positions once", () => {
    const x = embedTokens([3, 3], EMBEDDINGS);
    const p = createPositionalEncodingMatrix(2, 8);
    x.forEach((row, i) => row.forEach((v, j) => expect(v).toBeCloseTo((EMBEDDINGS.table[3]?.[j] ?? 0) + (p[i]?.[j] ?? 0), 12)));
    expect(x[0]).not.toEqual(x[1]); // the same word at two positions
    expect(problemOf(() => embedTokens([99], EMBEDDINGS))).toBe("shape-mismatch");
    expect(problemOf(() => embedTokens([], EMBEDDINGS))).toBe("too-long");
  });

  it("projects to one logit per vocabulary entry, tied to the embedding matrix", () => {
    const h = [[1, 0, 0, 0, 0, 0, 0, 0]];
    const logits = vocabularyProjection(h, MODEL);
    expect(logits[0]).toEqual(EMBEDDINGS.table.map((row) => row[0]));
  });
});

describe("cross-attention", () => {
  const decoder = embedTokens(TGT, EMBEDDINGS);
  const encoder = embedTokens(SRC, EMBEDDINGS);
  const weights = MODEL.decoder[0]!.crossAttention.weights;

  it("supports different source and target lengths: weights are [n_target × n_source]", () => {
    const r = crossAttention(decoder, encoder, weights, CONFIG, crossMask(TGT.length, EXAMPLE_SOURCE_REAL));
    expect(r.heads[0]?.weights).toHaveLength(4);
    expect(r.heads[0]?.weights[0]).toHaveLength(7);
    expect(r.output).toHaveLength(4);
    expect(r.output[0]).toHaveLength(8);
    for (const head of r.heads) for (const row of head.weights) expect(row[6]).toBe(0); // padded source token
  });

  it("takes queries from the decoder and keys and values from the encoder", () => {
    const r = crossAttention(decoder, encoder, weights, CONFIG);
    expect(r.query).toEqual(linearProjection(decoder, weights.wq));
    expect(r.key).toEqual(linearProjection(encoder, weights.wk));
    const head0 = scaledDotProductAttention(splitHeads(r.query, 2)[0]!, splitHeads(r.key, 2)[0]!, splitHeads(r.value, 2)[0]!);
    expect(r.heads[0]?.output).toEqual(head0.output);
    const other = crossAttention(decoder.map((row) => row.map((v) => v * 2)), encoder, weights, CONFIG);
    expect(other.key).toEqual(r.key); // K and V do not depend on the decoder
  });

  it("refuses states of the wrong width", () => {
    expect(problemOf(() => crossAttention([[1, 2]], encoder, weights, CONFIG))).toBe("shape-mismatch");
  });
});

describe("encoder-only", () => {
  it("is bidirectional: the first token attends to later tokens, never to padding", () => {
    const run = encoderForward(SRC, EXAMPLE_SOURCE_REAL, MODEL);
    const weights = run.blocks[0]!.attention.heads[0]!.weights;
    expect(weights[0]!.slice(1, 6).some((w) => w > 0)).toBe(true);
    for (const row of weights) expect(row[6]).toBe(0);
    expect(run.output).toHaveLength(7);
  });

  it("changing a later token changes earlier outputs (no causal isolation)", () => {
    const a = encoderForward(ids(["the", "cat", "sat"]), [true, true, true], MODEL).output;
    const b = encoderForward(ids(["the", "cat", "ran"]), [true, true, true], MODEL).output;
    expect(a[0]).not.toEqual(b[0]);
  });

  it("ignores what is written in padded positions", () => {
    const a = encoderForward(ids(["the", "cat", "<pad>"]), [true, true, false], MODEL).output;
    const b = encoderForward(ids(["the", "cat", "dog"]), [true, true, false], MODEL).output;
    closeRows(a.slice(0, 2), b.slice(0, 2));
  });
});

describe("decoder-only", () => {
  it("is causal: changing a later token never changes earlier outputs or logits", () => {
    const a = decoderOnlyForward(ids(["<bos>", "the", "cat", "sat"]), MODEL);
    const b = decoderOnlyForward(ids(["<bos>", "the", "cat", "ran"]), MODEL);
    closeRows(a.logits.slice(0, 3), b.logits.slice(0, 3));
    expect(a.logits[3]).not.toEqual(b.logits[3]);
  });

  it("produces [n × V] logits from the final norm through the tied head", () => {
    const run = decoderOnlyForward(TGT, MODEL);
    expect(run.logits).toHaveLength(4);
    expect(run.logits[0]).toHaveLength(12);
    closeRows(run.logits, vocabularyProjection(run.output, MODEL));
  });
});

describe("encoder-decoder", () => {
  const run = encoderDecoderForward(SRC, EXAMPLE_SOURCE_REAL, TGT, MODEL);

  it("encodes a source of 7 and decodes a target of 4, with cross-attention [4 × 7]", () => {
    expect(run.encoder.output).toHaveLength(7);
    expect(run.logits).toHaveLength(4);
    expect(run.layers[0]?.cross.heads[0]?.weights[0]).toHaveLength(7);
  });

  it("is causal over the target but sees the whole source", () => {
    const changedTarget = encoderDecoderForward(SRC, EXAMPLE_SOURCE_REAL, ids(["<bos>", "a", "cat", "ran"]), MODEL);
    closeRows(changedTarget.logits.slice(0, 3), run.logits.slice(0, 3));
    const changedSource = encoderDecoderForward(ids(["the", "dog", "sat", "on", "the", "mat", "<pad>"]), EXAMPLE_SOURCE_REAL, TGT, MODEL);
    expect(changedSource.logits[0]).not.toEqual(run.logits[0]);
  });

  it("ignores padded source tokens", () => {
    const other = encoderDecoderForward(ids(["the", "cat", "sat", "on", "the", "mat", "dog"]), EXAMPLE_SOURCE_REAL, TGT, MODEL);
    closeRows(other.logits, run.logits);
  });

  it("supports Post-LN decoder layers (the original Transformer) with three norms", () => {
    const post = buildModel("post");
    const layer = decoderLayer(embedTokens(TGT, EMBEDDINGS), embedTokens(SRC, EMBEDDINGS), post.decoder[0]!, "post", { self: decoderMask([true, true, true, true]), cross: crossMask(4, EXAMPLE_SOURCE_REAL) });
    expect(layer.norms).toHaveLength(3);
    for (const row of layer.output) expect(row.reduce((a, b) => a + b, 0)).toBeCloseTo(0, 10);
  });

  it("refuses mismatched padding flags", () => {
    expect(problemOf(() => encoderForward(SRC, [true], MODEL))).toBe("invalid-mask");
  });
});

describe("architecture parameter counts", () => {
  const gpt2 = { dModel: 768, heads: 12, dFf: 3072, ffn: "standard", norm: "layer", vocabSize: 50257, encoderLayers: 0, decoderLayers: 12, tiedEmbeddings: true } as const;

  it("reproduces GPT-2 small's 124,439,808 parameters once its 1,024 × 768 learned positions are added", () => {
    const count = architectureParameterCount("decoder-only", gpt2);
    expect(count.total + 1024 * 768).toBe(124_439_808);
  });

  it("adds cross-attention to every encoder-decoder decoder layer, and nothing to decoder-only ones", () => {
    const shared = { ...gpt2, encoderLayers: 6, decoderLayers: 6 };
    const encDec = architectureParameterCount("encoder-decoder", shared);
    const decOnly = architectureParameterCount("decoder-only", shared);
    expect(encDec.decoder - decOnly.decoder).toBe(6 * (4 * 768 * 768 + 4 * 768 + 2 * 768));
    expect(architectureParameterCount("encoder-only", shared).decoder).toBe(0);
    expect(architectureParameterCount("decoder-only", { ...gpt2, tiedEmbeddings: false }).head).toBe(50257 * 768);
  });
});
