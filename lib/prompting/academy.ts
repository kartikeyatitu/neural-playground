/**
 * Sports academy finances, computed by application code. These are the independent results that
 * hand-written "model" responses are compared against. Money is computed in whole cents (integers),
 * so 0.1 + 0.2 style floating-point drift cannot appear in a result.
 */

// #region academy-types
export interface AcademyInputs {
  readonly students: number;
  readonly monthlyFee: number;
  readonly coachingExpenses: number;
  readonly rent: number;
  readonly otherExpenses: number;
}

export type AcademyField = keyof AcademyInputs;

/** The raw text of each input field, exactly as typed. Parsed and validated by `parseAcademyInputs`. */
export type AcademyDraft = Readonly<Record<AcademyField, string>>;

export const ACADEMY_FIELDS: readonly { readonly id: AcademyField; readonly label: string; readonly whole: boolean; readonly max: number }[] = [
  { id: "students", label: "Number of students", whole: true, max: 100_000 },
  { id: "monthlyFee", label: "Monthly fee per student", whole: false, max: 1_000_000 },
  { id: "coachingExpenses", label: "Coaching expenses per month", whole: false, max: 1_000_000 },
  { id: "rent", label: "Rent per month", whole: false, max: 1_000_000 },
  { id: "otherExpenses", label: "Other monthly expenses", whole: false, max: 1_000_000 },
];
// #endregion

// #region parse-academy
export type ParsedAcademy = { readonly ok: true; readonly inputs: AcademyInputs } | { readonly ok: false; readonly errors: readonly { readonly field: AcademyField; readonly message: string }[] };

/**
 * Every field must be a plain non-negative number: digits, optionally a point and one or two
 * decimals (students: whole numbers only), at most the field's maximum. No signs, exponents or
 * thousands separators, so what the learner typed is exactly what is used.
 */
export function parseAcademyInputs(draft: AcademyDraft): ParsedAcademy {
  const errors: { field: AcademyField; message: string }[] = [];
  const values: Record<AcademyField, number> = { students: 0, monthlyFee: 0, coachingExpenses: 0, rent: 0, otherExpenses: 0 };
  for (const { id, label, whole, max } of ACADEMY_FIELDS) {
    const text = draft[id].trim();
    const pattern = whole ? /^\d+$/ : /^\d+(\.\d{1,2})?$/;
    if (text === "") errors.push({ field: id, message: `${label} is empty.` });
    else if (!pattern.test(text)) errors.push({ field: id, message: whole ? `${label} must be a whole number, such as 48.` : `${label} must be a number with at most two decimals, such as 120 or 99.50.` });
    else if (Number(text) > max) errors.push({ field: id, message: `${label} must be at most ${max.toLocaleString("en-US")}.` });
    else values[id] = Number(text);
  }
  return errors.length > 0 ? { ok: false, errors } : { ok: true, inputs: values };
}
// #endregion

// #region compute-academy
export type AcademyStepId = "revenue" | "expenses" | "profit" | "annual";

export interface AcademyStep {
  readonly id: AcademyStepId;
  readonly label: string;
  /** The calculation in the grammar `evaluateArithmetic` accepts, e.g. "48 × 120". */
  readonly expression: string;
  readonly value: number;
}

export interface AcademyFinances {
  readonly steps: readonly AcademyStep[];
  readonly revenue: number;
  readonly expenses: number;
  readonly profit: number;
  readonly annualProfit: number;
}

const toCents = (amount: number) => Math.round(amount * 100);
const fromCents = (cents: number) => cents / 100;

/** A money amount as plain text: "910", "-1200" or "99.5" (no separators, at most two decimals). */
export function formatAmount(amount: number): string {
  return String(Math.round(amount * 100) / 100);
}

/** Revenue, expenses, monthly profit and annual profit (12 months), each with its expression. */
export function computeAcademyFinances(i: AcademyInputs): AcademyFinances {
  const revenueCents = i.students * toCents(i.monthlyFee);
  const expensesCents = toCents(i.coachingExpenses) + toCents(i.rent) + toCents(i.otherExpenses);
  const profitCents = revenueCents - expensesCents;
  const annualCents = profitCents * 12;
  const [revenue, expenses, profit, annualProfit] = [revenueCents, expensesCents, profitCents, annualCents].map(fromCents) as [number, number, number, number];
  const f = formatAmount;
  return {
    revenue,
    expenses,
    profit,
    annualProfit,
    steps: [
      { id: "revenue", label: "Monthly revenue", expression: `${i.students} × ${f(i.monthlyFee)}`, value: revenue },
      { id: "expenses", label: "Monthly expenses", expression: `${f(i.coachingExpenses)} + ${f(i.rent)} + ${f(i.otherExpenses)}`, value: expenses },
      { id: "profit", label: "Monthly profit", expression: `${f(revenue)} - ${f(expenses)}`, value: profit },
      { id: "annual", label: "Annual profit", expression: `${f(profit)} × 12`, value: annualProfit },
    ],
  };
}

/** The question sent with the reasoning prompts, built from the current inputs. */
export function academyQuestion(i: AcademyInputs): string {
  const f = formatAmount;
  return `Our academy has ${i.students} students paying ${f(i.monthlyFee)} per month each. Monthly costs are coaching ${f(i.coachingExpenses)}, rent ${f(i.rent)} and other expenses ${f(i.otherExpenses)}. What is the annual profit, assuming the same every month?`;
}
// #endregion
