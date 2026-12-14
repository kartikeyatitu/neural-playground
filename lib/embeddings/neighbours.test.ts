import { describe, expect, it } from "vitest";
import { EXAMPLE_EMBEDDINGS, EXAMPLE_VOCABULARY } from "../../content/embeddings/example-data";
import { nearestNeighbours } from "./neighbours";

const near = (id: number, k: number) => nearestNeighbours(EXAMPLE_VOCABULARY, EXAMPLE_EMBEDDINGS, id, k);

describe("nearestNeighbours", () => {
  it("ranks by cosine similarity, most similar first (values worked by hand)", () => {
    // From cat: dog 0.82/(√0.9·√0.78) ≈ 0.979; the −0.015/(√0.9·√0.1425) ≈ −0.042;
    // and −0.15/(√0.9·√0.4125) ≈ −0.246; sat −0.26/(√0.9·√1.11) ≈ −0.260; ran −0.24/0.9 ≈ −0.267.
    const ranked = near(2, 5);
    expect(ranked.map((n) => n.token)).toEqual(["dog", "the", "and", "sat", "ran"]);
    expect(ranked[0]?.cosine).toBeCloseTo(0.82 / Math.sqrt(0.9 * 0.78), 12);
    expect(ranked[4]?.cosine).toBeCloseTo(-0.24 / 0.9, 12);
  });

  it("skips the query itself and the zero padding row", () => {
    const all = near(2, 10);
    expect(all.map((n) => n.token)).not.toContain("cat");
    expect(all.map((n) => n.token)).not.toContain("<pad>");
    expect(all).toHaveLength(5);
  });

  it("finds sat's nearest neighbour: ran", () => {
    expect(near(4, 1).map((n) => n.token)).toEqual(["ran"]);
  });

  it("rejects unknown IDs and invalid k", () => {
    expect(() => near(9, 1)).toThrow(RangeError);
    expect(() => near(2, 0)).toThrow(RangeError);
    expect(() => near(2, 1.5)).toThrow(RangeError);
  });
});
