/** The eight explorers of the Prompting Techniques lab, in tab order. The id is the URL hash. */
export const PT_EXPLORERS = [
  { id: "shots", label: "Shot comparison", summary: "Zero-, one- and few-shot prompts from the same editable examples. The technique is derived from the active examples." },
  { id: "roles", label: "Role prompting", summary: "The same task under two personas, and the difference between a persona and a message role." },
  { id: "contrastive", label: "Contrastive examples", summary: "GOOD and AVOID examples for SCIM 2.0 attribute mapping, with conflicts and gaps highlighted." },
  { id: "delimiters", label: "Delimiters", summary: "Trusted instructions and an untrusted document in Markdown, XML-style or JSON, with a synthetic injection attempt." },
  { id: "decomposition", label: "Task decomposition", summary: "Editable steps as one numbered prompt, beside a conceptual one-call-per-step workflow." },
  { id: "verify", label: "Generate and verify", summary: "Deterministic checks on hand-written candidate outputs, with corrections and a bounded number of attempts." },
  { id: "reasoning", label: "Reasoning and self-consistency", summary: "Reasoning prompts, sports academy finances computed by code, voting over hand-written responses, and arithmetic checks." },
  { id: "chaining", label: "Prompt chaining", summary: "A SQL workflow stage by stage, hypothetical latency, rule-based routing and bounded refinement. Nothing calls a model." },
] as const;

export type PtExplorerId = (typeof PT_EXPLORERS)[number]["id"];

/**
 * Hashes are "explorer" or "explorer.part", e.g. "chaining.routing". The explorer for a hash; the
 * first one for an empty or unknown hash.
 */
export function ptExplorerForHash(hash: string): (typeof PT_EXPLORERS)[number] {
  const [id = ""] = hash.split(".");
  return PT_EXPLORERS.find((e) => e.id === id) ?? PT_EXPLORERS[0];
}

/** The part named after the dot in the hash; the first part when it is missing or unknown. */
export function partForHash<T extends string>(hash: string, parts: readonly [{ readonly id: T }, ...{ readonly id: T }[]]): T {
  const [, part = ""] = hash.split(".");
  return (parts.find((p) => p.id === part) ?? parts[0]).id;
}
