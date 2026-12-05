import type { Metadata } from "next";
import { SectionComingSoon } from "@/components/learn/SectionComingSoon";
import { resolveModule } from "../resolve-module";

export async function generateMetadata({
  params,
}: PageProps<"/learn/[moduleId]/implement">): Promise<Metadata> {
  const { title } = resolveModule((await params).moduleId);
  return { title: `Implement · ${title}` };
}

/** /learn/<id>/implement: TypeScript and Python implementations (arrive in a later milestone). */
export default async function ModuleImplementPage({
  params,
}: PageProps<"/learn/[moduleId]/implement">) {
  const { title } = resolveModule((await params).moduleId);

  return (
    <SectionComingSoon heading="Implement">
      {`TypeScript and Python implementations of ${title}, with tests and exercises, arrive in a later milestone.`}
    </SectionComingSoon>
  );
}
