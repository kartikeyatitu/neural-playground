import { describe, expect, it } from "vitest";
import { CHAINING_PARTS } from "../../../lib/prompting/chaining-state";
import { REASONING_PARTS } from "../../../lib/prompting/reasoning-state";
import { PT_EXPLORERS, partForHash, ptExplorerForHash } from "./explorers";

describe("Prompting Techniques explorer hashes", () => {
  it("has eight explorers with unique ids", () => {
    const ids = PT_EXPLORERS.map((e) => e.id);
    expect(ids).toEqual(["shots", "roles", "contrastive", "delimiters", "decomposition", "verify", "reasoning", "chaining"]);
  });
  it("reads the explorer before the dot and the part after it, falling back to the first", () => {
    expect(ptExplorerForHash("chaining.routing").id).toBe("chaining");
    expect(ptExplorerForHash("chaining").id).toBe("chaining");
    expect(ptExplorerForHash("").id).toBe("shots");
    expect(ptExplorerForHash("nope.routing").id).toBe("shots");
    expect(partForHash("chaining.routing", CHAINING_PARTS)).toBe("routing");
    expect(partForHash("chaining", CHAINING_PARTS)).toBe("workflow");
    expect(partForHash("chaining.unknown", CHAINING_PARTS)).toBe("workflow");
    expect(partForHash("reasoning.votes", REASONING_PARTS)).toBe("votes");
  });
});
