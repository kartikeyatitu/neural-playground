import { Callout } from "@/components/learn/lesson/Callout";
import { MessageBuilderLab } from "./MessageBuilderLab";

/**
 * The Messages and Roles Experiment. A Server Component: the heading and explanation are static
 * HTML; only the builder below is a Client Component.
 */
export function MessagesAndRolesExperiment() {
  return (
    <div className="flex flex-col gap-6">
      <header className="flex flex-col gap-2">
        <h2 className="text-xl font-semibold tracking-tight text-fg sm:text-2xl">Message Builder</h2>
        <p className="max-w-3xl text-base leading-7 text-muted">
          Build a conversation message by message, reorder it, switch history on and off, and see the request body each configuration would produce.
        </p>
      </header>
      <Callout
        tone="note"
        title="Local only: no API is called"
        text="Everything here runs in your browser on your own text. No request is sent to any model, so there are no responses to show; the assistant turns in the example were written by hand. The role names and JSON shape are a provider-neutral teaching format: real tool results also need the tool call they answer, and each provider documents its own request structure."
      />
      <MessageBuilderLab />
    </div>
  );
}
