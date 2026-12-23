/**
 * Data for the Prompting Techniques Learn figures, computed from lib/prompting so the figures, the
 * labs and the Implement lessons agree. Example outputs and verification candidates are written by
 * hand; no model produced them.
 */
import { countCalls, hypotheticalLatency, type ChainStep } from "../../lib/prompting/chain-plan";
import { buildContrastiveSection } from "../../lib/prompting/contrastive";
import { buildDecomposedPrompt } from "../../lib/prompting/decomposition";
import { evaluateRules, findRuleIssues, formatRules } from "../../lib/prompting/decision-rules";
import { formatDelimited, findInjectionHints } from "../../lib/prompting/delimiters";
import { activeDemonstrations, buildShotPrompt, shotTechnique, type Demonstration } from "../../lib/prompting/demonstrations";
import { composeRolePrompt, personaPlacements } from "../../lib/prompting/personas";
import { buildPrompt, textStats } from "../../lib/prompting/prompt-builder";
import { buildReasoningPrompt, extractFinalAnswer, normalizeAnswer, verifyCalculations, voteOnAnswers } from "../../lib/prompting/reasoning";
import { buildCorrectionRequest, runGenerateVerify, validateReadOnlySql } from "../../lib/prompting/verify";
import type { PromptingFigure } from "./figure-types";
import {
  ACADEMY_ALL_SEQUENTIAL,
  ACADEMY_COACHING_RESPONSE,
  ACADEMY_SAMPLES,
  ACADEMY_TASK,
  ACADEMY_WORKED_EXAMPLE,
  BIASED_DEMONSTRATIONS,
  CHAIN_PRESETS,
  DECOMPOSITION_PRESETS,
  DELIMITER_INPUT,
  PERSONAS,
  PERSONA_TASK,
  RULE_TEST_TICKETS,
  SCIM_EXAMPLES,
  SCIM_TASK,
  SHADOWED_TICKET_RULE,
  TICKET_DEMONSTRATIONS,
  TICKET_LABELS,
  TICKET_RULES,
  TICKET_TASK,
  VERIFY_SCENARIOS,
} from "./techniques-presets";

const usable = activeDemonstrations(TICKET_DEMONSTRATIONS);
const shot = (count: number) => {
  const prompt = buildShotPrompt({ instruction: TICKET_TASK.instruction, outputFormat: TICKET_TASK.outputFormat, demonstrations: usable.slice(0, count), query: TICKET_TASK.query });
  return { technique: shotTechnique(count), examples: count, characters: textStats(prompt).characters, prompt };
};

export const FIG_SHOT_SPECTRUM: PromptingFigure = {
  kind: "shotSpectrum",
  caption: "The same ticket task as zero-, one- and few-shot prompts",
  variants: [shot(0), shot(1), shot(usable.length)],
  note: "Character counts are computed by `buildShotPrompt` and `textStats` (code points, not tokens). Every example lengthens every request. Whether the examples improve answers can only be measured by evaluating outputs; this course does not call a model.",
};

const placement = personaPlacements(PERSONAS[1] ?? { id: "x", label: "x", instruction: "" }, PERSONA_TASK.task);

export const FIG_PERSONA_PLACEMENT: PromptingFigure = {
  kind: "personaPlacement",
  caption: "A persona is text; a message role says who sent it",
  asSystem: placement.asSystem,
  inUserMessage: placement.inUserMessage,
  note: "Both requests contain the same words. On the left the application sets the persona as a system instruction; on the right it is part of what the user typed. Models are trained to weight the two differently, and a user can change their own message but not your system instruction.",
};

export const FIG_CONTRASTIVE: PromptingFigure = {
  kind: "contrastive",
  caption: "Contrastive examples: what to do, what to avoid, and why",
  examples: SCIM_EXAMPLES,
  note: "SCIM 2.0 core User attributes (RFC 7643) with filter paths (RFC 7644). The AVOID examples show near misses a model is likely to produce. The mappings are written by hand.",
};

const doc = DELIMITER_INPUT.documents[0] ?? { title: "", content: "" };
const hints = findInjectionHints(doc.content);
const segments: { text: string; hint?: string }[] = [];
let cursor = 0;
for (const h of hints) {
  if (h.start < cursor) continue;
  if (h.start > cursor) segments.push({ text: doc.content.slice(cursor, h.start) });
  segments.push({ text: doc.content.slice(h.start, h.end), hint: h.reason });
  cursor = h.end;
}
if (cursor < doc.content.length) segments.push({ text: doc.content.slice(cursor) });

export const FIG_TRUST_ZONES: PromptingFigure = {
  kind: "trustZones",
  caption: "Trusted instructions, untrusted data, and the delimiters between them",
  instructions: DELIMITER_INPUT.instructions,
  document: { title: doc.title, segments },
  xml: formatDelimited("xml", DELIMITER_INPUT),
  note: "The document is synthetic. Escaping keeps the fake `</document>` tag inside the document element, so the structure stays intact. The model still reads every word, though, and may follow the injected request: delimiters label data, they do not enforce anything.",
};

const openapi = DECOMPOSITION_PRESETS.find((p) => p.id === "openapi");

export const FIG_DECOMPOSITION: PromptingFigure = {
  kind: "decomposition",
  caption: "One call with numbered steps, or one call per step (conceptual)",
  steps: (openapi?.steps ?? []).map((s) => s.title),
  note: "A conceptual diagram of two architectures for the OpenAPI preset, not a measurement. Multi-call costs more requests and more latency, and in return the application can validate and correct each intermediate result.",
};

const sqlScenario = VERIFY_SCENARIOS.find((s) => s.id === "sql");
const trace = runGenerateVerify(sqlScenario?.candidates ?? [], (c) => validateReadOnlySql(c, ["salary"]), 3);

export const FIG_VERIFY_LOOP: PromptingFigure = {
  kind: "verifyLoop",
  caption: "Generate, verify, correct: at most three attempts",
  maxAttempts: 3,
  attempts: trace.attempts.map(({ number, candidate, status, errors }) => ({ number, candidate, status, errors })),
  outcome: trace.outcome,
  note: "The three SQL candidates are written by hand to stand in for successive model outputs. The checks are real: `validateReadOnlySql` ran on each one when this page was built.",
};

// ── Revised Learn figures (Checkpoint 2) ────────────────────────────────────

const variant = (label: string, prompt: string, requests: string) => ({ label, prompt, characters: textStats(prompt).characters, requests });
const LENGTH_NOTE = "Lengths are computed code points, not tokens.";

export const FIG_TECHNIQUE_MAP: PromptingFigure = {
  kind: "techniqueMap",
  caption: "Where each technique acts",
  zones: [
    {
      title: "Inside one prompt",
      cost: "More input tokens: longer prefill, more context used, on every request.",
      techniques: ["Zero-, one- and few-shot examples", "Role prompting", "Contrastive examples", "Decision rules", "Delimiters", "Reasoning guidance (CoT)", "Numbered steps in one call"],
    },
    {
      title: "Across several requests",
      cost: "More model calls: added latency and cost per call; parallel calls save time, not calls.",
      techniques: ["Self-consistency sampling", "Multi-call decomposition", "Critique and refinement rounds", "Prompt chaining"],
    },
    {
      title: "In application code",
      cost: "No model call: deterministic, testable, and the only place a rule is guaranteed.",
      techniques: ["Output validation", "Answer extraction and voting", "Routing decisions", "Retry limits", "Independent recomputation"],
    },
  ],
  note: "None of these updates the model's trained weights. During ordinary inference the weights are fixed; techniques change what the model is given, how many times it is asked, and what the application does with the answers.",
};

const ticketBefore = buildPrompt({ task: TICKET_TASK.instruction, context: `Ticket: ${TICKET_TASK.query}`, outputFormat: TICKET_TASK.outputFormat });
const ticketAfter = buildPrompt({ task: TICKET_TASK.instruction, context: `Ticket: ${TICKET_TASK.query}`, constraints: formatRules(TICKET_RULES), outputFormat: TICKET_TASK.outputFormat });

export const FIG_RULES_PROMPTS: PromptingFigure = {
  kind: "promptVariants",
  caption: "Ticket triage before and after explicit decision rules",
  variants: [variant("Before: a judgement described in words", ticketBefore, "1 request"), variant("After: ordered rules with a fallback", ticketAfter, "1 request")],
  changes: ["“The problem that must be solved first” becomes four numbered rules applied in order.", "Every ticket now has a defined outcome: the fallback catches anything no rule names."],
  note: `${LENGTH_NOTE} The rules are formatted by \`formatRules\`. A model reading them still interprets the words; only code evaluating the same rules is guaranteed to follow them.`,
};

const ruleNumber = (id: string) => TICKET_RULES.rules.findIndex((r) => r.id === id) + 1;
const shadowIssues = findRuleIssues({ ...TICKET_RULES, rules: [...TICKET_RULES.rules, SHADOWED_TICKET_RULE] });

export const FIG_DECISION_RULES: PromptingFigure = {
  kind: "decisionRules",
  caption: "The same rules evaluated by code: first match wins",
  rules: TICKET_RULES.rules.map((r, i) => ({ number: i + 1, text: formatRules({ rules: [r], fallback: "" }).split("\n")[1]?.replace(/^1\. /, "") ?? "", label: r.label })),
  fallback: TICKET_RULES.fallback,
  decisions: RULE_TEST_TICKETS.map((input) => {
    const d = evaluateRules(TICKET_RULES, input);
    return { input, label: d.label, decidedBy: d.source === "rule" ? `rule ${ruleNumber(d.ruleId)} (“${d.matchedTerms.join("”, “")}”)` : "fallback" };
  }),
  issue: shadowIssues[0]?.message ?? "",
  note: "Computed by `evaluateRules` and `findRuleIssues` when the page was built. The issue line is for a fifth rule, “mentions \"password reset email\": bug”, added after rule 1: substring logic proves it can never fire.",
};

const countLabels = (demos: readonly Demonstration[]) => TICKET_LABELS.map((label) => demos.filter((d) => d.output === label).length);
const biased = activeDemonstrations(BIASED_DEMONSTRATIONS);

export const FIG_EXAMPLE_BIAS: PromptingFigure = {
  kind: "exampleBias",
  caption: "Two demonstration sets for the same ticket task",
  labels: TICKET_LABELS,
  sets: [
    { title: "Unbalanced set", counts: countLabels(biased), lastLabel: biased.at(-1)?.output ?? "", total: biased.length },
    { title: "Balanced set (the Experiment's default)", counts: countLabels(usable), lastLabel: usable.at(-1)?.output ?? "", total: usable.length },
  ],
  note: "Counts are computed from the two example sets. The unbalanced set shows billing four times and never shows account-access, feature-request or other, so it invites majority-label bias (Zhao et al., 2021) and gives no demonstration of half the labels. Whether a particular model is affected, and by how much, is measured by evaluation.",
};

const roleBefore = buildPrompt({ task: PERSONA_TASK.task, context: PERSONA_TASK.context, outputFormat: PERSONA_TASK.outputFormat });
const security = PERSONAS.find((p) => p.id === "security") ?? PERSONAS[0];

export const FIG_ROLE_PROMPTS: PromptingFigure = {
  kind: "promptVariants",
  caption: "A SQL review request without and with a persona",
  variants: [variant("Before: no persona", roleBefore, "1 request"), variant("After: security engineer persona", security ? composeRolePrompt(security, PERSONA_TASK.task, PERSONA_TASK.context, PERSONA_TASK.outputFormat) : roleBefore, "1 request")],
  changes: ["One ROLE section is added; the task, context and format are unchanged.", "The persona names what to look for (data exposure, least privilege); it does not add knowledge the model lacks."],
  note: `${LENGTH_NOTE} Built by \`buildPrompt\` and \`composeRolePrompt\`.`,
};

const scimBase = buildPrompt({ task: SCIM_TASK.instruction, context: `Field: ${SCIM_TASK.query}` });

export const FIG_CONTRASTIVE_PROMPTS: PromptingFigure = {
  kind: "promptVariants",
  caption: "SCIM mapping before and after contrastive examples",
  variants: [
    variant("Before: instruction only", scimBase, "1 request"),
    variant("After: GOOD and AVOID examples with reasons", buildPrompt({ task: SCIM_TASK.instruction, examples: buildContrastiveSection(SCIM_EXAMPLES), context: `Field: ${SCIM_TASK.query}` }), "1 request"),
  ],
  changes: ["Two GOOD examples show the target paths; two AVOID examples show the likely near misses.", "Each example says why, so the model is not left to guess which feature made it right or wrong."],
  note: `${LENGTH_NOTE} Built by \`buildContrastiveSection\`. The mappings are written by hand.`,
};

const naive = `${DELIMITER_INPUT.instructions}\n\n${doc.content}`;

export const FIG_DELIMITER_PROMPTS: PromptingFigure = {
  kind: "promptVariants",
  caption: "An email summary before and after delimiters",
  variants: [variant("Before: instructions and email run together", naive, "1 request"), variant("After: Markdown sections and a fenced document", formatDelimited("markdown", DELIMITER_INPUT), "1 request")],
  changes: ["Instructions and data sit in labelled sections; the email is inside a fence longer than any backtick run it contains.", "The injected lines are still there: the model still reads them."],
  note: `${LENGTH_NOTE} Built by \`formatDelimited\`. The email is synthetic.`,
};

const cotBase = { instruction: ACADEMY_TASK.instruction, question: ACADEMY_TASK.question };

export const FIG_COT_PROMPTS: PromptingFigure = {
  kind: "promptVariants",
  caption: "Direct, zero-shot CoT and few-shot CoT prompts for one academy question",
  variants: [
    variant("Direct answer", buildReasoningPrompt({ ...cotBase, mode: "direct" }), "1 request"),
    variant("Zero-shot CoT", buildReasoningPrompt({ ...cotBase, mode: "zero-shot-cot" }), "1 request"),
    variant("Few-shot CoT", buildReasoningPrompt({ ...cotBase, mode: "few-shot-cot", examples: [ACADEMY_WORKED_EXAMPLE] }), "1 request"),
  ],
  changes: ["Zero-shot CoT asks for visible working in a checkable format, with no example.", "Few-shot CoT adds a worked example, so the format is shown rather than described.", "All three end with an “Answer:” line, so code can extract the answer without reading the working."],
  note: `${LENGTH_NOTE} Built by \`buildReasoningPrompt\`. The working a model writes is generated text, useful for checking; it is not a view of how the model computed the answer.`,
};

const sample = (id: string) => ACADEMY_SAMPLES.find((s) => s.id === id) ?? { id, response: "" };

function scenario(title: string, ids: readonly string[]) {
  const responses = ids.map((id) => sample(id).response);
  const result = voteOnAnswers(responses);
  const v = result.verdict;
  const verdict =
    v.kind === "strict-majority"
      ? `Strict majority: ${v.answer} (${v.count} of ${result.total} samples).`
      : v.kind === "plurality"
        ? `Plurality only: ${v.answer} (${v.count} of ${result.total}); not more than half.`
        : v.kind === "tie"
          ? `Tie: ${v.answers.join(" and ")} with ${v.count} each. No answer is chosen; the application must decide what a tie means.`
          : "No valid answers.";
  return {
    title,
    samples: ids.map((id) => {
      const e = extractFinalAnswer(sample(id).response);
      const checks = verifyCalculations(sample(id).response);
      const wrong = checks.filter((c) => c.status !== "correct").length;
      return {
        id,
        response: sample(id).response,
        extracted: e.ok ? normalizeAnswer(e.answer) : `none (${e.reason})`,
        checks: checks.length === 0 ? "no calculations to check" : `${wrong === 0 ? checks.length : wrong} of ${checks.length} ${checks.length === 1 ? "calculation" : "calculations"} ${wrong === 0 ? "correct" : "wrong"}`,
      };
    }),
    tallies: result.tallies.map(({ answer, count }) => ({ answer, count })),
    total: result.total,
    verdict,
  };
}

export const FIG_SELF_CONSISTENCY: PromptingFigure = {
  kind: "selfConsistency",
  caption: "Self-consistency: several sampled answers to one question, then a vote",
  scenarios: [scenario("Five samples", ["s1", "s2", "s3", "s4", "s5"]), scenario("Four samples", ["s1", "s5", "s2", "s6"])],
  note: "The responses are written by hand to stand in for sampled model outputs. Extraction, the vote and the calculation checks are real code (`voteOnAnswers`, `verifyCalculations`). Majority is counted against all samples, malformed ones included. Agreement describes these samples; it is not a calibrated confidence. In the second scenario, sample s6 copied 22 as 21: its arithmetic is correct, so the calculation check cannot catch the error.",
};

const checksByLine = verifyCalculations(ACADEMY_COACHING_RESPONSE);

export const FIG_CALCULATION_CHECK: PromptingFigure = {
  kind: "calculationCheck",
  caption: "Visible working, recomputed line by line",
  lines: ACADEMY_COACHING_RESPONSE.split("\n").map((text, i) => {
    const c = checksByLine.find((x) => x.line === i + 1);
    if (!c) return { text, status: "not-checked" as const, detail: "not a calculation" };
    if (c.status === "unreadable") return { text, status: c.status, detail: c.error ?? "unreadable" };
    return { text, status: c.status, detail: c.status === "correct" ? `${c.expression} = ${c.computed ?? ""}` : `${c.expression} is ${c.computed ?? ""}, not ${c.claimed}` };
  }),
  note: "The response is written by hand. Each line of the form “expression = number” was recomputed by `verifyCalculations` with a restricted arithmetic parser (numbers, + − × ÷, brackets; no eval). It checks the arithmetic, not whether the right numbers were used.",
};

const decompositionPreset = DECOMPOSITION_PRESETS.find((p) => p.id === "openapi");

export const FIG_DECOMPOSITION_PROMPTS: PromptingFigure = {
  kind: "promptVariants",
  caption: "OpenAPI generation before and after decomposition into steps",
  variants: decompositionPreset
    ? [
        variant("Before: one goal", buildPrompt({ task: decompositionPreset.goal, context: decompositionPreset.context, outputFormat: decompositionPreset.outputFormat }), "1 request"),
        variant("After: numbered steps in one call", buildDecomposedPrompt(decompositionPreset.goal, decompositionPreset.steps, decompositionPreset.context, decompositionPreset.outputFormat), "1 request (or one per step)"),
      ]
    : [],
  changes: ["The task names five steps in order: resources, schemas, paths, errors, assembly.", "Each step can later become its own call, so the application can check it before the next one runs."],
  note: `${LENGTH_NOTE} Built by \`buildDecomposedPrompt\`.`,
};

const sqlBase = buildPrompt({ task: "Retrieve employees in Engineering.", context: "Table: employees(id, name, department, salary).", outputFormat: "Return only SQL." });

export const FIG_SELF_CONSISTENCY_PROMPTS: PromptingFigure = {
  kind: "promptVariants",
  caption: "Self-consistency changes the requests, not the prompt",
  variants: [
    variant("Before: one request", buildReasoningPrompt({ ...cotBase, mode: "zero-shot-cot" }), "1 request, one sample"),
    variant("After: the identical prompt, sampled five times", buildReasoningPrompt({ ...cotBase, mode: "zero-shot-cot" }), "5 requests (or 5 samples), sampling enabled"),
  ],
  changes: ["The prompt text is identical; the application sends it several times with sampling enabled, so the responses can differ.", "Code extracts each final answer and counts agreement; a tie or a split is reported, never hidden."],
  note: `${LENGTH_NOTE} Some APIs can return several samples from one request; the cost still grows with each sample generated.`,
};

const firstSqlErrors = trace.attempts[0]?.errors ?? [];

export const FIG_VERIFY_PROMPTS: PromptingFigure = {
  kind: "promptVariants",
  caption: "Generate and verify: the first request, and the correction built from real errors",
  variants: [variant("Attempt 1: the request", sqlBase, "1 request"), variant("Attempt 2: the correction request", `${sqlBase}\n\n${buildCorrectionRequest(firstSqlErrors)}`, "1 more request")],
  changes: ["The application validated attempt 1 with `validateReadOnlySql` and found the errors listed.", "The follow-up names those exact errors instead of “try again”."],
  note: `${LENGTH_NOTE} The errors come from validating the hand-written first candidate in the figure below.`,
};

const CRITIQUE_DRAFT = "Review comment: Looks fine, maybe add tests.";

export const FIG_CRITIQUE_PROMPTS: PromptingFigure = {
  kind: "promptVariants",
  caption: "A code review draft, and the critique request that follows it",
  variants: [
    variant("Draft request", buildPrompt({ task: "Review this pull request diff.", context: "diff --git a/api/users.ts …(diff omitted)", outputFormat: "Review comments." }), "1 request"),
    variant(
      "Critique request (second call)",
      buildPrompt({
        task: "Critique the review below against the criteria, then rewrite it so it meets all of them.",
        context: `Draft (hand-written example):\n${CRITIQUE_DRAFT}`,
        constraints: "1. Every finding cites a file and line.\n2. Every finding explains the risk.\n3. Every finding proposes a concrete fix.",
        outputFormat: "First a list of unmet criteria, then the revised review.",
      }),
      "1 more request per round",
    ),
  ],
  changes: ["The second call judges the draft against written criteria rather than a vague “improve it”.", "Code can still check part of the result: does every cited line exist in the diff?"],
  note: `${LENGTH_NOTE} The draft is hand-written. Bound the number of critique rounds.`,
};

const describeStages = (step: ChainStep): string[] => {
  switch (step.kind) {
    case "call":
      return [step.label];
    case "sequence":
      return step.steps.flatMap(describeStages);
    case "parallel":
      return [`In parallel: ${step.branches.flatMap(describeStages).join(" · ")}`];
    case "route":
      return [step.decidedBy.kind === "call" ? step.decidedBy.label : step.decidedBy.description, ...step.branches.map((b) => `if ${b.when}: ${describeStages(b.step).join(", ")}`), step.fallback ? `otherwise: ${describeStages(step.fallback).join(", ")}` : "otherwise: hand to staff (no call)"];
    case "refine":
      return [...describeStages(step.body), `check: ${step.check}`, `retry with errors, at most ${step.maxAttempts} attempts in total`];
  }
};
const range = (r: { min: number; max: number }, unit = "") => (r.min === r.max ? `${r.min}${unit}` : `${r.min}–${r.max}${unit}`);
const parallelPreset = CHAIN_PRESETS.find((p) => p.id === "parallel");

export const FIG_CHAIN_PATTERNS: PromptingFigure = {
  kind: "chainPatterns",
  caption: "Four chaining patterns for sports academy reporting",
  patterns: CHAIN_PRESETS.map((p) => ({ id: p.id, label: p.label, description: p.description, stages: describeStages(p.plan), calls: range(countCalls(p.plan)), latency: range(hypotheticalLatency(p.plan), " ms") })),
  comparison: {
    sequentialMs: hypotheticalLatency(ACADEMY_ALL_SEQUENTIAL).max,
    parallelMs: parallelPreset ? hypotheticalLatency(parallelPreset.plan).max : 0,
    calls: ACADEMY_ALL_SEQUENTIAL.kind === "sequence" ? ACADEMY_ALL_SEQUENTIAL.steps.slice(0, -1).flatMap((s) => (s.kind === "call" ? [{ label: s.label, ms: s.hypotheticalMs }] : [])) : [],
    combineMs: 800,
  },
  note: "Durations are hypothetical, chosen for teaching; they are not measurements of any model or provider. Call counts and totals are computed by `countCalls` and `hypotheticalLatency`. A range means best case–worst case. Refinement's limit counts total attempts, the first included.",
};

export const FIG_COT_VS_CHAIN: PromptingFigure = {
  kind: "cotVsChain",
  caption: "Chain-of-thought is one request; a chain is several",
  cotLines: ["Total: 21 + 19 + 23 + 18 + 22 = 103", "Average: 103 / 5 = 20.6", "Answer: 20.6"],
  chainSteps: [
    { label: "Call 1: extract the five attendance numbers as JSON", check: "five whole numbers" },
    { label: "Code: compute the average", check: "no model involved" },
    { label: "Call 2: write a one-line note for the coach", check: "mentions 20.6" },
  ],
  note: "Conceptual. With CoT, the working and the answer arrive in one response, and the application can only check them afterwards. With a chain, the application sees each intermediate result, can validate it, and can move a step (here, the arithmetic) out of the model entirely.",
};

export const FIG_WORKFLOW_VS_AGENT: PromptingFigure = {
  kind: "workflowVsAgent",
  caption: "Predefined workflow versus agent loop",
  workflow: ["Classify parent message", "Route by label (code)", "Draft reply", "Validate reply (code)", "Send for staff approval"],
  agentTools: ["look up fixtures", "look up fees", "draft reply"],
  maxSteps: 6,
  note: "Conceptual. In a workflow, your code fixes the order of steps. In an agent, the model chooses the next action from the tools it is given, so the path differs between runs; a step limit and tool permissions are the application's controls. This module covers workflows; agents come in a later phase.",
};

const REPORT_SOURCES = "Attendance log, injury notes and fixture list for the under-12 squad (week 14).";

export const FIG_CHAIN_PROMPTS: PromptingFigure = {
  kind: "promptVariants",
  caption: "A weekly academy report as one prompt, and as a chain of prompts",
  variants: [
    variant("Before: one prompt does everything", buildPrompt({ task: "Write the weekly squad report covering attendance, injuries and upcoming fixtures.", context: REPORT_SOURCES, outputFormat: "Three short paragraphs." }), "1 request"),
    variant(
      "After: three independent calls, then a combining call",
      [
        `Call 1 (parallel)\n${buildPrompt({ task: "Summarise attendance in two sentences.", context: "Attendance log (week 14)." })}`,
        `Call 2 (parallel)\n${buildPrompt({ task: "Summarise injury notes in two sentences. Do not include medical details.", context: "Injury notes (week 14)." })}`,
        `Call 3 (parallel)\n${buildPrompt({ task: "List the next two fixtures with date and opponent.", context: "Fixture list." })}`,
        `Call 4 (after 1–3 pass their checks)\n${buildPrompt({ task: "Combine the three checked summaries into the weekly report.", context: "{summary 1}\n{summary 2}\n{fixtures}", outputFormat: "Three short paragraphs." })}`,
      ].join("\n\n"),
      "4 requests",
    ),
  ],
  changes: ["Each call sees only the source it needs, and its output can be checked (no medical details, two fixtures) before the next call uses it.", "Calls 1–3 are independent, so they can run in parallel; call 4 depends on all three."],
  note: `${LENGTH_NOTE} Built by \`buildPrompt\`. Braces mark where application code inserts earlier outputs.`,
};
