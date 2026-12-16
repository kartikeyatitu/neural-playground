import { describe, expect, it } from "vitest";
import { EXPLORERS } from "./explorers";

describe("Positional Encoding explorers", () => {
  it("lists the six explorers in teaching order with unique, URL-safe IDs", () => {
    const ids = EXPLORERS.map((explorer) => explorer.id);
    expect(ids).toEqual(["order", "sinusoidal", "frequencies", "learned", "rope", "compare"]);
    for (const id of ids) expect(id).toMatch(/^[a-z0-9]+(-[a-z0-9]+)*$/);
  });
});
