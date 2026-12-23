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
    }
  | {
      /** The same task as zero-, one- and few-shot prompts, with real character counts. */
      kind: "shotSpectrum";
      caption: string;
      variants: readonly { technique: string; examples: number; characters: number; prompt: string }[];
      note: string;
    }
  | {
      /** One persona placed as a system instruction or inside the user's message. */
      kind: "personaPlacement";
      caption: string;
      asSystem: readonly FigureMessage[];
      inUserMessage: readonly FigureMessage[];
      note: string;
    }
  | {
      /** GOOD and AVOID examples side by side. */
      kind: "contrastive";
      caption: string;
      examples: readonly { kind: "positive" | "negative"; input: string; output: string; explanation: string }[];
      note: string;
    }
  | {
      /** Trusted instructions and an untrusted document, with the injected phrases marked. */
      kind: "trustZones";
      caption: string;
      instructions: string;
      document: { title: string; segments: readonly { text: string; hint?: string }[] };
      xml: string;
      note: string;
    }
  | {
      /** One call with numbered steps versus one call per step (conceptual). */
      kind: "decomposition";
      caption: string;
      steps: readonly string[];
      note: string;
    }
  | {
      /** A bounded generate-and-verify loop and one computed trace. */
      kind: "verifyLoop";
      caption: string;
      maxAttempts: number;
      attempts: readonly { number: number; candidate: string; status: "accepted" | "rejected"; errors: readonly string[] }[];
      outcome: string;
      note: string;
    }
  | {
      /** The same task before and after applying a technique (or three stages of it), with computed lengths. */
      kind: "promptVariants";
      caption: string;
      variants: readonly { label: string; prompt: string; characters: number; requests: string }[];
      /** What changed between the variants, in plain words. */
      changes: readonly string[];
      note: string;
    }
  | {
      /** Advantages, limitations, uses and common mistakes of one technique. Rendered as a grid, not a figure. */
      kind: "profile";
      technique: string;
      advantages: readonly string[];
      limitations: readonly string[];
      useCases: readonly string[];
      mistakes: readonly string[];
    }
  | {
      /** Where each technique acts: inside one prompt, across several requests, or in application code. */
      kind: "techniqueMap";
      caption: string;
      zones: readonly { title: string; cost: string; techniques: readonly string[] }[];
      note: string;
    }
  | {
      /** Ordered decision rules evaluated by code on sample tickets, plus any rule issues found. */
      kind: "decisionRules";
      caption: string;
      rules: readonly { number: number; text: string; label: string }[];
      fallback: string;
      decisions: readonly { input: string; label: string; decidedBy: string }[];
      issue: string;
      note: string;
    }
  | {
      /** Label counts of two demonstration sets, and the label each set ends with. */
      kind: "exampleBias";
      caption: string;
      labels: readonly string[];
      sets: readonly { title: string; counts: readonly number[]; lastLabel: string; total: number }[];
      note: string;
    }
  | {
      /** Sampled responses (hand-written), the answer extracted from each, and the computed vote. */
      kind: "selfConsistency";
      caption: string;
      scenarios: readonly {
        title: string;
        samples: readonly { id: string; response: string; extracted: string; checks: string }[];
        tallies: readonly { answer: string; count: number }[];
        total: number;
        verdict: string;
      }[];
      note: string;
    }
  | {
      /** A response's calculation lines, each recomputed independently. */
      kind: "calculationCheck";
      caption: string;
      lines: readonly { text: string; status: "correct" | "wrong" | "unreadable" | "not-checked"; detail: string }[];
      note: string;
    }
  | {
      /** The four chaining patterns with computed call counts and hypothetical latency, plus a sequential-versus-parallel comparison. */
      kind: "chainPatterns";
      caption: string;
      patterns: readonly { id: string; label: string; description: string; stages: readonly string[]; calls: string; latency: string }[];
      comparison: { sequentialMs: number; parallelMs: number; calls: readonly { label: string; ms: number }[]; combineMs: number };
      note: string;
    }
  | {
      /** Chain-of-thought (one request) beside prompt chaining (several requests with checks between them). */
      kind: "cotVsChain";
      caption: string;
      cotLines: readonly string[];
      chainSteps: readonly { label: string; check: string }[];
      note: string;
    }
  | {
      /** A predefined workflow (code fixes the path) beside an agent loop (the model picks the next action). */
      kind: "workflowVsAgent";
      caption: string;
      workflow: readonly string[];
      agentTools: readonly string[];
      maxSteps: number;
      note: string;
    };
