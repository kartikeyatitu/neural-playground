import type { Metadata } from "next";
import { SectionComingSoon } from "@/components/learn/SectionComingSoon";
import { resolveModule } from "../resolve-module";

export async function generateMetadata({
  params,
}: PageProps<"/learn/[moduleId]/experiment">): Promise<Metadata> {
  const { title } = resolveModule((await params).moduleId);
  return { title: `Experiment · ${title}` };
}

/** /learn/<id>/experiment: interactive playground (arrives in a later milestone). */
export default async function ModuleExperimentPage({
  params,
}: PageProps<"/learn/[moduleId]/experiment">) {
  const { title } = resolveModule((await params).moduleId);

  return (
    <SectionComingSoon heading="Experiment">
      {`The interactive ${title} playground arrives in a later milestone. You'll be able to change inputs and watch each step of the algorithm update.`}
    </SectionComingSoon>
  );
}
