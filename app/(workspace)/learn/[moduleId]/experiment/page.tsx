import type { Metadata } from "next";
import { TokenizationExperiment } from "@/components/experiments/tokenization/TokenizationExperiment";
import { SectionComingSoon } from "@/components/learn/SectionComingSoon";
import { resolveModule } from "../resolve-module";

export async function generateMetadata({
  params,
}: PageProps<"/learn/[moduleId]/experiment">): Promise<Metadata> {
  const { title } = resolveModule((await params).moduleId);
  return { title: `Experiment · ${title}` };
}

/**
 * /learn/<id>/experiment: the interactive playground for a module.
 * Modules with an experiment render it here; keep this in sync with EXPERIMENT_PREVIEWS
 * in content/module-registry.ts, which drives the tab badge. The rest show "coming soon".
 */
export default async function ModuleExperimentPage({
  params,
}: PageProps<"/learn/[moduleId]/experiment">) {
  const learningModule = resolveModule((await params).moduleId);

  if (learningModule.id === "tokenization") return <TokenizationExperiment />;

  return (
    <SectionComingSoon heading="Experiment">
      {`The interactive ${learningModule.title} playground arrives in a later milestone. You'll be able to change inputs and watch each step of the algorithm update.`}
    </SectionComingSoon>
  );
}
