import { describe, expect, it } from "vitest";
import { MAP_ARCHITECTURES, MAP_BLOCK, MAP_BLOCK_MODULES, MAP_INPUT, MAP_LOOP, MAP_OUTPUT } from "./curriculum-map";
import { requireModule } from "./module-registry";
import { MODULE_IDS } from "./modules";

describe("curriculum map", () => {
  const all = [...MAP_INPUT, ...MAP_BLOCK, ...MAP_OUTPUT].flatMap((s) => s.modules).concat(MAP_LOOP.modules, MAP_ARCHITECTURES.modules, MAP_BLOCK_MODULES);

  it("places every LLM Fundamentals module somewhere (the map shows the model, not the later phases)", () => {
    for (const id of MODULE_IDS.filter((id) => requireModule(id).group === "llm-fundamentals")) expect(all, id).toContain(id);
  });

  it("treats multi-head attention as the form of the attention layer, not a separate stage", () => {
    const stagesWithMha = [...MAP_INPUT, ...MAP_BLOCK, ...MAP_OUTPUT].filter((s) => s.modules.includes("multi-head-attention"));
    expect(stagesWithMha).toHaveLength(1);
    expect(stagesWithMha[0]?.modules).toContain("self-attention");
  });

  it("shows positions both where they are added (absolute) and where RoPE acts (inside attention)", () => {
    expect(MAP_INPUT.some((s) => s.modules.includes("positional-encoding"))).toBe(true);
    expect(MAP_BLOCK.find((s) => s.tone === "attention")?.modules).toContain("positional-encoding");
  });

  it("has one residual addition per sub-layer inside the block", () => {
    expect(MAP_BLOCK.filter((s) => s.tone === "residual")).toHaveLength(2);
    expect(MAP_BLOCK.filter((s) => s.tone === "attention" || s.tone === "ffn")).toHaveLength(2);
  });
});
