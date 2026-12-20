import { existsSync, readdirSync, readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { MODULE_IDS, learningModules } from "../../../content/modules";
import { getModule } from "../../../content/module-registry";
import { DEDICATED_ROUTE_MODULES, NO_MODULE_PLACEHOLDER, genericRouteModuleIds, hasDedicatedRoute } from "./dedicated-routes";

const LEARN_DIR = path.join(__dirname, "../../../app/(workspace)/learn");
const PAGES = ["layout.tsx", "page.tsx", "experiment/page.tsx", "implement/page.tsx"];

describe("dedicated module routes", () => {
  it("always gives the generic route at least one param (Cache Components), and a placeholder is never a module", () => {
    const ids = genericRouteModuleIds();
    expect(ids.length).toBeGreaterThan(0);
    for (const id of ids) if (id !== NO_MODULE_PLACEHOLDER) expect(hasDedicatedRoute(id as (typeof MODULE_IDS)[number])).toBe(false);
    expect(getModule(NO_MODULE_PLACEHOLDER)).toBeUndefined();
  });

  it("gives every module with a published Experiment or Implement its own route folder", () => {
    for (const learningModule of learningModules) {
      const { experiment, implement } = learningModule.availability;
      if (experiment || implement) expect(hasDedicatedRoute(learningModule.id), learningModule.id).toBe(true);
    }
  });

  it("has all four route files for each dedicated module", () => {
    for (const id of DEDICATED_ROUTE_MODULES) {
      for (const file of PAGES) expect(existsSync(path.join(LEARN_DIR, id, file)), `${id}/${file}`).toBe(true);
    }
  });

  it("lists every module folder that exists, and nothing else", () => {
    const folders = readdirSync(LEARN_DIR, { withFileTypes: true })
      .filter((entry) => entry.isDirectory() && !entry.name.startsWith("["))
      .map((entry) => entry.name)
      .sort();
    expect(folders).toEqual([...DEDICATED_ROUTE_MODULES].sort());
    for (const folder of folders) expect(MODULE_IDS).toContain(folder);
  });

  it("never imports another module's lab from a dedicated page", () => {
    for (const id of DEDICATED_ROUTE_MODULES) {
      for (const file of PAGES) {
        const source = readFileSync(path.join(LEARN_DIR, id, file), "utf8");
        const labs = [...source.matchAll(/@\/components\/(?:experiments|implement)\/([\w-]+)\//g)].map((m) => m[1]);
        for (const lab of labs) expect(lab, `${id}/${file}`).toBe(id);
      }
    }
  });
});
