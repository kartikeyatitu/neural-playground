import type { Metadata } from "next";
import Link from "next/link";
import { Callout } from "@/components/learn/lesson/Callout";
import { PromptStudio } from "@/components/studio/PromptStudio";

export const metadata: Metadata = {
  title: "Prompt Studio",
  description: "Build a provider-neutral model request, check it against the model's capabilities and the server limits, run it when model execution is available, and inspect it.",
};

/**
 * /playground/prompt-studio: an unnumbered workspace within Prompt Engineering. The page shell is
 * static, so its text holds for every deployment; the Studio (a client island) asks the server at
 * runtime whether model execution is available and shows that state.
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
        <p className="max-w-3xl text-sm text-muted sm:text-base">Build a request, check it against the model&apos;s capabilities and the server limits, run it when execution is available, and inspect it.</p>
      </header>
      <Callout
        tone="note"
        title="When a model is called"
        text="Run first checks the request in your browser with the same rules the server uses. It is sent to a model only when this deployment has model execution turned on and you have signed in with an access code; the status in the Response panel says which applies. Otherwise nothing you type leaves this page."
      />
      <PromptStudio />
    </div>
  );
}
