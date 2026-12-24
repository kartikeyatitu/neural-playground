import type { Metadata } from "next";
import Link from "next/link";
import { Callout } from "@/components/learn/lesson/Callout";
import { PromptStudio } from "@/components/studio/PromptStudio";

export const metadata: Metadata = {
  title: "Prompt Studio",
  description: "Build a provider-neutral model request, check it against the model's capabilities and the server limits, and inspect it.",
};

/**
 * /playground/prompt-studio: an unnumbered workspace within Prompt Engineering. The page shell is
 * static; the Studio is a client island. No model is called in this milestone.
 */
export default function PromptStudioPage() {
  return (
    <div className="mx-auto flex w-full max-w-7xl flex-col gap-6 px-4 py-8 sm:px-6 sm:py-10 lg:px-8">
      <header className="flex flex-col gap-3">
        <nav aria-label="Breadcrumb">
          <ol className="flex flex-wrap items-center gap-1 text-xs text-muted">
            <li>
              <Link href="/learn#group-prompt-engineering" className="rounded hover:text-fg focus-visible:outline-2 focus-visible:outline-accent">
                Prompt Engineering
              </Link>
            </li>
            <li aria-hidden="true">/</li>
            <li aria-current="page" className="text-fg">
              Prompt Studio
            </li>
          </ol>
        </nav>
        <h1 className="text-3xl font-semibold tracking-tight text-fg sm:text-4xl">Prompt Studio</h1>
        <p className="max-w-3xl text-sm text-muted sm:text-base">Build a request, check it against the model&apos;s capabilities and the server limits, and inspect it.</p>
      </header>
      <Callout
        tone="note"
        title="No model is called yet"
        text="This first version builds and validates the provider-neutral request in your browser with the same checks the server will use. Sending it to a model arrives in a later milestone, behind sign-in and spending limits. Nothing you type leaves this page."
      />
      <PromptStudio />
    </div>
  );
}
