/**
 * Figures of the Prompt Engineering Learn lessons. Plain data, computed in ./lesson-figures.ts
 * from lib/prompting, and drawn by components/prompting/PromptingFigure.tsx (a Server Component:
 * these figures are static and ship no client JavaScript).
 */
import type { MessageRole } from "../../lib/prompting/messages";
import type { PromptSectionId } from "../../lib/prompting/prompt-builder";

export interface FigureMessage {
  role: MessageRole;
  content: string;
  /** Shown beside the message: why it matters in this figure. */
  annotation?: string;
}

export type PromptingFigure =
  | {
      /** The running prompt, one band per component, with what each contributes. */
      kind: "anatomy";
      caption: string;
      sections: readonly { id: PromptSectionId; heading: string; content: string; contribution: string }[];
      assembled: string;
      characters: number;
      note: string;
    }
  | {
      /** Complete prompt beside the same prompt with one component removed. */
      kind: "ablation";
      caption: string;
      removed: PromptSectionId;
      complete: readonly { id: PromptSectionId; heading: string; content: string }[];
      leftOpen: string;
      note: string;
    }
  | {
      /** What a prompt requests versus what application code enforces. */
      kind: "guarantees";
      caption: string;
      note: string;
    }
  | {
      /** One concatenated string beside the same content as role-tagged messages. */
      kind: "stringVsMessages";
      caption: string;
      single: string;
      messages: readonly FigureMessage[];
      note: string;
    }
  | {
      /** A conversation, and which of its messages a request without history would send. */
      kind: "conversation";
      caption: string;
      messages: readonly FigureMessage[];
      /** Index of each message in the request without history (true = sent). */
      sentWithoutHistory: readonly boolean[];
      note: string;
    }
  | {
      /** Each request to a stateless API resends the history: characters per request, computed. */
      kind: "requestGrowth";
      caption: string;
      requests: readonly { label: string; roles: readonly MessageRole[]; characters: number }[];
      note: string;
    }
  | {
      /** Stateless requests versus server-managed conversation state. */
      kind: "statefulness";
      caption: string;
      note: string;
    }
  | {
      /** Instruction priority and factual trust are separate questions. */
      kind: "priorityTrust";
      caption: string;
      items: readonly { source: string; role: MessageRole; priority: "higher" | "lower" | "none"; trust: string }[];
      note: string;
    };
