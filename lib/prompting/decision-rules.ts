/**
 * Explicit decision rules: an ordered list of "if the text matches this condition, use this label",
 * with a fallback. The same rules can be evaluated deterministically by code (this file) or written
 * into a prompt for a model to interpret. Only the first is guaranteed to follow them exactly.
 * Pure functions; nothing here calls a model.
 */
import { normalizeForComparison } from "./demonstrations";

// #region decision-rule-types
/**
 * A condition on the input text, as a discriminated union: the `kind` field tells TypeScript which
 * other fields exist. Terms are matched as case-insensitive substrings after normalisation.
 */
export type RuleCondition =
  | { readonly kind: "containsAny"; readonly terms: readonly string[] }
  | { readonly kind: "containsAll"; readonly terms: readonly string[] };

export interface DecisionRule {
  readonly id: string;
  readonly condition: RuleCondition;
  readonly label: string;
}

/** Rules are tried in order; the first match wins. `fallback` is used when nothing matches. */
export interface RuleSet {
  readonly rules: readonly DecisionRule[];
  readonly fallback: string;
}

export type RuleDecision =
  | { readonly source: "rule"; readonly label: string; readonly ruleId: string; readonly matchedTerms: readonly string[] }
  | { readonly source: "fallback"; readonly label: string };
// #endregion

// #region evaluate-rules
/** Terms after normalisation, with blank terms removed. */
function cleanTerms(terms: readonly string[]): string[] {
  return terms.map(normalizeForComparison).filter((t) => t !== "");
}

/** The terms of `condition` found in `text`, or null when the condition does not match. */
export function matchCondition(condition: RuleCondition, text: string): string[] | null {
  const haystack = normalizeForComparison(text);
  const terms = cleanTerms(condition.terms);
  const found = terms.filter((t) => haystack.includes(t));
  switch (condition.kind) {
    case "containsAny":
      return found.length > 0 ? found : null;
    case "containsAll":
      // An empty term list never matches: "all of nothing" would match every input by accident.
      return terms.length > 0 && found.length === terms.length ? found : null;
  }
}

/** Ordered evaluation: the first rule whose condition matches decides; otherwise the fallback. */
export function evaluateRules(ruleSet: RuleSet, text: string): RuleDecision {
  for (const rule of ruleSet.rules) {
    const matched = matchCondition(rule.condition, text);
    if (matched) return { source: "rule", label: rule.label, ruleId: rule.id, matchedTerms: matched };
  }
  return { source: "fallback", label: ruleSet.fallback };
}
// #endregion

// #region format-rules
function describeCondition(condition: RuleCondition): string {
  const quoted = condition.terms.map((t) => `"${t.trim()}"`).join(", ");
  return condition.kind === "containsAny" ? `mentions any of ${quoted}` : `mentions all of ${quoted}`;
}

/** The rules as numbered prompt text, in evaluation order, ending with the fallback. */
export function formatRules(ruleSet: RuleSet): string {
  const lines = ruleSet.rules.map((rule, i) => `${i + 1}. If the ticket ${describeCondition(rule.condition)}: ${rule.label}`);
  return ["Apply these rules in order and use the first one that matches:", ...lines, `Otherwise: ${ruleSet.fallback}`].join("\n");
}
// #endregion

// #region rule-issues
export type RuleIssueCode = "conflict" | "duplicate" | "unreachable" | "empty-condition";

export interface RuleIssue {
  readonly code: RuleIssueCode;
  readonly severity: "error" | "warning";
  readonly ids: readonly string[];
  readonly message: string;
}

/**
 * True when every input that matches `later` must also match `earlier`, using only substring
 * semantics: a term that contains another term implies it ("charged twice" implies "charged").
 * Returns false whenever that cannot be proven, so it never reports a rule unreachable by guesswork.
 */
export function implies(later: RuleCondition, earlier: RuleCondition): boolean {
  const l = cleanTerms(later.terms);
  const e = cleanTerms(earlier.terms);
  if (l.length === 0 || e.length === 0) return false;
  const covers = (term: string, other: string) => term.includes(other);
  if (earlier.kind === "containsAny") {
    // Earlier fires if any of its terms is present.
    return later.kind === "containsAny"
      ? l.every((lt) => e.some((et) => covers(lt, et))) // whichever later term matched, an earlier term is inside it
      : l.some((lt) => e.some((et) => covers(lt, et))); // all later terms are present, so one suffices
  }
  // Earlier fires only if all of its terms are present.
  return later.kind === "containsAny"
    ? l.every((lt) => e.every((et) => covers(lt, et)))
    : e.every((et) => l.some((lt) => covers(lt, et)));
}

function sameCondition(a: RuleCondition, b: RuleCondition): boolean {
  const ta = cleanTerms(a.terms).sort();
  const tb = cleanTerms(b.terms).sort();
  return a.kind === b.kind && ta.length === tb.length && ta.every((t, i) => t === tb[i]);
}

/**
 * Conflict (error): two rules with the same condition and different labels; only the first can
 * ever fire, so the second is dead and contradicts it. Duplicate, unreachable and empty conditions
 * are warnings. Unreachable is reported only when `implies` proves it.
 */
export function findRuleIssues(ruleSet: RuleSet): RuleIssue[] {
  const issues: RuleIssue[] = [];
  const { rules } = ruleSet;
  rules.forEach((rule, i) => {
    if (cleanTerms(rule.condition.terms).length === 0) {
      issues.push({ code: "empty-condition", severity: "warning", ids: [rule.id], message: `Rule ${i + 1} has no terms, so it never matches.` });
      return;
    }
    const earlier = rules.slice(0, i).find((r) => sameCondition(r.condition, rule.condition));
    if (earlier) {
      const same = earlier.label === rule.label;
      issues.push({
        code: same ? "duplicate" : "conflict",
        severity: same ? "warning" : "error",
        ids: [earlier.id, rule.id],
        message: same ? `Rule ${i + 1} repeats an earlier rule.` : `Rule ${i + 1} has the same condition as an earlier rule but a different label (${earlier.label} versus ${rule.label}); it can never fire.`,
      });
      return;
    }
    const shadow = rules.slice(0, i).find((r) => implies(rule.condition, r.condition));
    if (shadow) issues.push({ code: "unreachable", severity: "warning", ids: [shadow.id, rule.id], message: `Rule ${i + 1} can never fire: every ticket it matches is already caught by rule ${rules.indexOf(shadow) + 1} (${shadow.label}).` });
  });
  return issues.sort((a, b) => (a.severity === b.severity ? 0 : a.severity === "error" ? -1 : 1));
}
// #endregion
