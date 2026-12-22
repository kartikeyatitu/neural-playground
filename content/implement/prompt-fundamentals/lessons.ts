/**
 * The Prompt Fundamentals Implementation Lab. Code is never written here: lessons name snippets of
 * the real source (code-snippets.generated.ts), and every worked result below is computed by the
 * functions themselves when this module loads.
 */
import { SQL_PROMPT } from "../../prompt-engineering/prompt-presets";
import { deriveView, initialPromptState, promptBuilderReducer } from "../../../lib/prompting/prompt-builder-state";
import { PROMPT_SECTION_IDS, ablatePrompt, buildPrompt, normalizeContent, promptSections, textStats, validatePrompt } from "../../../lib/prompting/prompt-builder";
import type { PromptCourseLessonId } from "../../../lib/prompting-course/registry";
import type { GuidedLessonContent } from "../types";

const LEARN = "/learn/prompt-fundamentals";
const LAB = "/learn/prompt-fundamentals/experiment";
const show = (text: string) => JSON.stringify(text);

const sqlPrompt = buildPrompt(SQL_PROMPT);
const sqlStats = textStats(sqlPrompt);
const withoutConstraints = ablatePrompt(SQL_PROMPT, ["constraints"]);
const toggled = promptBuilderReducer(initialPromptState(), { type: "toggle", id: "constraints" });

export const PF_LESSONS: readonly GuidedLessonContent<PromptCourseLessonId>[] = [
  {
    id: "prompt-types",
    title: "Typing a prompt configuration",
    summary: "String literal unions, as const, optional properties",
    objectives: [
      "Derive a string literal union from a constant array with `as const`.",
      "Describe a prompt with an interface whose properties are optional.",
      "Explain what `exactOptionalPropertyTypes` changes about optional properties.",
    ],
    concept: [
      "Before writing any logic, decide what data the code works on. A prompt here has six named components, so the first step is to make those six names a type: a `PromptSectionId` can only be one of them, and a typo such as `\"outputformat\"` becomes a compile error instead of a missing section at run time.",
      "The names are written once, in an array, and the type is derived from it. That keeps the order (which the prompt is assembled in) and the type (which the compiler checks) from drifting apart: add a seventh component to the array and every `Record<PromptSectionId, …>` in the project stops compiling until it handles it.",
      "The configuration itself is an interface with optional properties, because a real prompt rarely uses all six components. Optional means the property may be absent; code that reads it must handle `undefined`.",
    ],
    code: [
      { snippet: "prompt-section-ids", caption: "The component names, their order and their headings" },
      { snippet: "prompt-config", caption: "The configuration and one assembled section" },
    ],
    walkthrough: [
      { snippet: "prompt-section-ids", line: 'export const PROMPT_SECTION_IDS = ["role", "task", "context", "constraints", "examples", "outputFormat"] as const;', explanation: "`as const` makes the array readonly and keeps each element's literal type, so TypeScript knows it holds exactly these six strings in this order, not just `string[]`." },
      { snippet: "prompt-section-ids", line: "export type PromptSectionId = (typeof PROMPT_SECTION_IDS)[number];", explanation: "`typeof` takes the array's type; indexing it with `[number]` asks for the type of any element: the union `\"role\" | \"task\" | … | \"outputFormat\"`." },
      { snippet: "prompt-section-ids", line: "export const PROMPT_SECTION_HEADINGS: Readonly<Record<PromptSectionId, string>> = {", explanation: "A `Record` keyed by the union must have exactly one entry per component: forgetting one, or adding an unknown key, fails to compile." },
      { snippet: "prompt-config", line: "  readonly role?: string;", explanation: "`?` makes the property optional and `readonly` stops code from reassigning it. With `exactOptionalPropertyTypes`, writing `role: undefined` is an error: leave the property out instead." },
    ],
    dataFlow: [
      "The six names live in one array, `PROMPT_SECTION_IDS`.",
      "The type `PromptSectionId` is derived from that array at compile time; nothing exists at run time.",
      "`PromptConfig` uses the same names as optional properties, so `config[id]` is valid for every id and has type `string | undefined`.",
    ],
    worked: {
      caption: "Values read from the real constants",
      rows: [
        { label: "PROMPT_SECTION_IDS.length", working: "six components", result: String(PROMPT_SECTION_IDS.length) },
        { label: "PROMPT_SECTION_IDS.join(\", \")", working: "assembly order", result: PROMPT_SECTION_IDS.join(", ") },
        { label: "SQL_PROMPT.examples", working: "the running example has no examples", result: show(SQL_PROMPT.examples) },
      ],
    },
    concepts: [
      { name: "String literal union", why: "A type whose values are a fixed set of strings. Gives autocomplete and catches typos." },
      { name: "`as const`", why: "Freezes a literal at the type level: readonly, and every value keeps its literal type." },
      { name: "Indexed access type `T[number]`", why: "The element type of an array or tuple type." },
      { name: "Optional properties and `exactOptionalPropertyTypes`", why: "`?` means “may be absent”. The compiler flag also forbids storing an explicit `undefined`, which keeps “missing” and “set” distinct." },
      { name: "`Readonly<Record<K, V>>`", why: "An object with exactly the keys of K, none of which can be reassigned." },
    ],
    alternatives: [
      { option: "A TypeScript `enum`", tradeOff: "Also gives named constants, but generates run-time code, and string unions are simpler to serialise and compare." },
      { option: "Six separate `string` parameters", tradeOff: "Works for one function, but every caller must pass all six in the right order; an object with named, optional properties is self-documenting." },
      { option: "`Partial<Record<PromptSectionId, string>>`", tradeOff: "Equivalent shape and shorter, but the explicit interface documents each property and is easier to read in an editor tooltip." },
    ],
    exercises: [
      { task: "Add a seventh component, `audience`, between role and task. Which files must change before the project compiles again?", hint: "Search for every `Record<PromptSectionId, …>`.", solution: "The array (order), `PROMPT_SECTION_HEADINGS`, `PromptConfig`, `SECTION_PURPOSE`, and the UI's label and colour records. The compiler lists every Record that is now missing a key, which is exactly why the type is derived from the array." },
      { task: "Why does `const config: PromptConfig = { task: \"T\", role: undefined }` fail to compile here?", hint: "Look at tsconfig.json.", solution: "`exactOptionalPropertyTypes` is on, so an optional property may be absent but may not hold `undefined`. Remove `role` instead." },
    ],
    mistakes: [
      { mistake: "Typing ids as plain `string`", consequence: "A misspelt id compiles, and the section silently never appears in the prompt." },
      { mistake: "Writing the union by hand next to the array", consequence: "The two drift apart; the array gains an id the type does not allow, or the other way round." },
    ],
    related: [{ label: "The six components in the Learn lesson", href: `${LEARN}#anatomy` }],
    quiz: [
      { question: "What is `(typeof PROMPT_SECTION_IDS)[number]`?", options: ["The union of the six id strings", "The number 6", "`string`", "The index of an id"], answer: 0, explanation: "Indexing an array type with `number` gives its element type; with `as const`, that is the literal union." },
      { question: "Without `as const`, what would `PromptSectionId` be?", options: ["`string`", "The same union", "`never`", "A compile error"], answer: 0, explanation: "A mutable array of strings is `string[]`, whose element type is `string`." },
      { question: "With `exactOptionalPropertyTypes`, which object is a valid `PromptConfig`?", options: ["`{ task: \"T\" }`", "`{ task: \"T\", role: undefined }`", "`{ task: 3 }`", "`{ instructions: \"T\" }`"], answer: 0, explanation: "Optional properties may be absent, not explicitly undefined; unknown keys and wrong types fail." },
    ],
  },
  {
    id: "assembling-prompts",
    title: "Assembling a prompt with pure functions",
    summary: "filter, map, destructuring, template literals, join",
    objectives: [
      "Write pure functions and explain why they are easy to test and reuse.",
      "Filter out empty and excluded sections, map sections into strings and join them.",
      "Use object destructuring and template literals.",
      "State the time and space complexity of building a prompt.",
    ],
    concept: [
      "Assembling a prompt is a pipeline over the six component ids: drop the ones the learner switched off, look up and clean each one's text, drop the ones that are empty, turn each remaining section into text, and join those texts with blank lines.",
      "Every step is a pure function: its result depends only on its arguments, and it changes nothing outside itself. The same configuration therefore always gives the same prompt, the Learn figures, the Experiment and these lessons can call the same code, and tests need no setup.",
      "Order comes from `PROMPT_SECTION_IDS`, never from the configuration object. Object key order in JavaScript follows insertion order, so relying on it would make the prompt depend on how a caller happened to write the object literal.",
    ],
    code: [
      { snippet: "normalize-content", caption: "Cleaning one component's text" },
      { snippet: "prompt-sections", caption: "Choosing and cleaning the sections" },
      { snippet: "build-prompt", caption: "Rendering and joining them" },
    ],
    walkthrough: [
      { snippet: "normalize-content", line: '  return (text ?? "").replace(/\\r\\n?/g, "\\n").trim();', explanation: "`??` replaces `undefined` with `\"\"`. The regular expression turns Windows (`\\r\\n`) and old Mac (`\\r`) line endings into `\\n`. `trim()` removes whitespace at both ends only, so inner line breaks survive." },
      { snippet: "prompt-sections", line: "  return PROMPT_SECTION_IDS.filter((id) => !excluded.includes(id))", explanation: "Start from the fixed order and drop excluded ids. `filter` returns a new array; the constant is untouched." },
      { snippet: "prompt-sections", line: "    .map((id) => ({ id, heading: PROMPT_SECTION_HEADINGS[id], content: normalizeContent(config[id]) }))", explanation: "Turn each id into a section object. `{ id }` is shorthand for `{ id: id }`; the parentheses around the object stop `{` being read as a function body." },
      { snippet: "prompt-sections", line: '    .filter((section) => section.content !== "");', explanation: "Drop sections whose cleaned text is empty, so no heading ever appears with nothing under it." },
      { snippet: "build-prompt", line: "  const { heading, content } = section; // object destructuring", explanation: "Destructuring copies two properties into local constants in one statement." },
      { snippet: "build-prompt", line: "  return `${heading}\\n${content}`; // template literal", explanation: "Backticks allow `${…}` placeholders and escapes such as `\\n`: heading, newline, content." },
      { snippet: "build-prompt", line: '  return promptSections(config, excluded).map(renderSection).join("\\n\\n");', explanation: "Map each section to its text, then join with a blank line between sections. `join` on an empty array gives `\"\"`." },
    ],
    dataFlow: [
      "`PromptConfig` (six optional strings) and the excluded ids go into `promptSections`.",
      "`filter` drops excluded ids → `map` builds `{ id, heading, content }` with cleaned content → `filter` drops empty content.",
      "`buildPrompt` maps each section through `renderSection` (`HEADING\\ncontent`) and joins them with `\\n\\n`.",
      "The result is one string: what the Experiment previews and copies.",
    ],
    worked: {
      caption: "The running example, computed by buildPrompt",
      rows: [
        { label: "promptSections(SQL_PROMPT)", working: "examples is empty, so it is dropped", result: `${promptSections(SQL_PROMPT).length} sections` },
        { label: "normalizeContent(\"  a\\r\\nb \")", working: "trim ends, \\r\\n → \\n", result: show(normalizeContent("  a\r\nb ")) },
        { label: "buildPrompt(SQL_PROMPT)", working: "5 sections, 2 lines each, 4 blank lines between", result: `${sqlStats.lines} lines, ${sqlStats.characters} characters` },
        { label: "first line", working: "the first section's heading", result: show(sqlPrompt.split("\n")[0] ?? "") },
      ],
    },
    concepts: [
      { name: "Pure function", why: "Same input, same output, no side effects. Easy to test, cache and reuse on the server or in the browser." },
      { name: "`Array.prototype.filter` / `map` / `join`", why: "Declarative steps that each return a new value instead of changing an array in place." },
      { name: "Object destructuring", why: "`const { a, b } = obj` reads several properties at once." },
      { name: "Template literals", why: "Strings with `${expression}` placeholders and real line breaks." },
      { name: "Nullish coalescing `??`", why: "Uses the right-hand value only for `null` or `undefined`, not for `\"\"`." },
    ],
    complexity: {
      time: "O(n), where n is the total length of all component text: each character is cleaned, copied and joined a constant number of times.",
      auxiliary: "O(n): the cleaned contents and the intermediate array of section strings.",
      total: "O(n): auxiliary space plus the returned prompt, which is about n characters plus the headings.",
      note: "There are always at most six sections, so the number of sections is a constant; only text length matters.",
    },
    alternatives: [
      { option: "One `for` loop that appends to a string", tradeOff: "Slightly fewer intermediate arrays, but mixes choosing, cleaning and formatting; the pipeline keeps each step separately testable." },
      { option: "A template engine (Handlebars, Mustache)", tradeOff: "Useful for larger templates with loops and conditions (see the Prompt Templates module); a dependency is not justified for six fixed sections." },
      { option: "Keeping empty sections with a placeholder", tradeOff: "Makes the structure visible, but sends the model headings with no content, which can itself be read as an instruction." },
    ],
    exercises: [
      { task: "Change the format so each heading ends with a colon and the content follows on the same line, e.g. `TASK: Retrieve…`. Which single function changes?", hint: "Only one function knows how a section is written.", solution: "`renderSection`: return `${heading}: ${content}`. Nothing else needs to change, which is the benefit of separating formatting from selection." },
      { task: "Predict `buildPrompt({ task: \"\\n\\n List rows \\n\" , examples: \" \" })`.", hint: "Clean first, then filter.", solution: "`\"TASK\\nList rows\"`: the task is trimmed and the whitespace-only examples are dropped." },
    ],
    mistakes: [
      { mistake: "Iterating `Object.keys(config)` to order sections", consequence: "The prompt order depends on how the object was written; two equal configs can produce different prompts." },
      { mistake: "Checking `if (text)` before trimming", consequence: "`\"   \"` is truthy, so a whitespace-only section produces a heading with nothing under it." },
      { mistake: "Using `trim()` on every line", consequence: "Indentation inside examples or code in the context is destroyed." },
    ],
    related: [
      { label: "Build prompts in the Experiment", href: `${LAB}#builder` },
      { label: "Anatomy of the running example", href: `${LEARN}#anatomy` },
    ],
    quiz: [
      { question: "Why does `buildPrompt` take its order from `PROMPT_SECTION_IDS`?", options: ["So the result never depends on how the config object was written", "Because objects have no keys", "To make it faster", "Because `map` requires an array"], answer: 0, explanation: "Object key order follows insertion order, which callers control. The constant array makes the order fixed." },
      { question: "What does `[\"A\", \"B\"].join(\"\\n\\n\")` return?", options: ["`\"A\\n\\nB\"`", "`\"A\\nB\"`", "`[\"A\", \"\\n\\n\", \"B\"]`", "`\"AB\"`"], answer: 0, explanation: "The separator goes between elements only." },
      { question: "Which property makes `buildPrompt` pure?", options: ["It reads only its arguments and changes nothing", "It is exported", "It returns a string", "It uses arrow functions"], answer: 0, explanation: "Purity is about inputs, outputs and side effects, not syntax." },
    ],
  },
  {
    id: "counting-and-validation",
    title: "Counting characters and validating input",
    summary: "Code points versus UTF-16, errors versus warnings",
    objectives: [
      "Count characters by Unicode code point and explain why `length` differs.",
      "Return validation issues as data, with severity, instead of throwing.",
      "Explain why no token count is shown.",
    ],
    concept: [
      "The builder shows a character count, and a count is only useful if everyone agrees what it counts. JavaScript strings are sequences of UTF-16 code units, so `\"🙂\".length` is 2. `Array.from(text)` iterates by Unicode code point instead, so the emoji counts as 1. Even that is not what a person sees as one character in every case: some emoji are several code points joined together. The UI says exactly what is counted.",
      "Token counts are deliberately absent. A token count depends on a particular model's tokenizer (Module 01), and estimating one with a rule of thumb would present a guess as a measurement.",
      "Validation returns a list of issues instead of throwing at the first problem. The learner sees every issue at once, each with a severity: an error means the prompt cannot do its job (no task), a warning means it can but leaves something open (no output format). The length limits are this playground's, not any model's context window.",
    ],
    code: [
      { snippet: "count-characters", caption: "Counting code points and lines" },
      { snippet: "validate-prompt", caption: "Validation as data" },
    ],
    walkthrough: [
      { snippet: "count-characters", line: '  return { characters: Array.from(text).length, lines: text === "" ? 0 : text.split("\\n").length };', explanation: "`Array.from` splits a string into code points. `split(\"\\n\")` on empty text would give one empty line, so empty text is special-cased to 0 lines." },
      { snippet: "validate-prompt", line: "  const has = (id: PromptSectionId) => sections.some((section) => section.id === id);", explanation: "A small helper closed over `sections`: validation checks the prompt that would actually be sent, after exclusions and empty sections are removed." },
      { snippet: "validate-prompt", line: '  return issues.sort((a, b) => (a.severity === b.severity ? 0 : a.severity === "error" ? -1 : 1));', explanation: "Errors first. `sort` is stable in modern JavaScript, so issues of the same severity keep their order. It sorts in place, which is safe here because `issues` is a local array." },
    ],
    dataFlow: [
      "The UI passes the current config and excluded ids to `validatePrompt`.",
      "It rebuilds the sections that would be sent, then checks: task present, each section and the whole prompt within limits, output format present.",
      "It returns issues sorted errors first; the UI renders them as a list. Nothing is thrown, so typing never interrupts the page.",
    ],
    worked: {
      caption: "Computed by textStats and validatePrompt",
      rows: [
        { label: "textStats(\"café 🙂\").characters", working: "c, a, f, é, space, 🙂", result: String(textStats("café 🙂").characters) },
        { label: "\"café 🙂\".length", working: "the emoji is two UTF-16 code units", result: String("café 🙂".length) },
        { label: "validatePrompt(SQL_PROMPT)", working: "task and output format present", result: `${validatePrompt(SQL_PROMPT).length} issues` },
        { label: "validatePrompt(SQL_PROMPT, [\"outputFormat\"])", working: "the output format is switched off", result: validatePrompt(SQL_PROMPT, ["outputFormat"]).map((i) => `${i.code} (${i.severity})`).join(", ") },
      ],
    },
    concepts: [
      { name: "UTF-16 code units versus code points", why: "`length` counts code units; `Array.from` and `for…of` iterate code points." },
      { name: "Discriminated severity", why: "`\"error\" | \"warning\"` lets the UI style and sort issues without parsing messages." },
      { name: "Errors as values", why: "Returning issues keeps validation pure and lets the UI show all problems at once; exceptions are for situations the caller cannot continue from." },
    ],
    complexity: {
      time: "O(n) in the total text length: the sections are rebuilt and the prompt counted once.",
      auxiliary: "O(n) for the rebuilt sections and prompt string.",
      total: "O(n): the returned issue list has at most 8 entries (one per section plus two), so it is constant.",
      note: "`textStats` itself is O(n) time and O(n) auxiliary space, because `Array.from` builds an array of code points.",
    },
    alternatives: [
      { option: "`text.length`", tradeOff: "O(1) and fine for limits, but counts emoji as 2 and would disagree with what learners expect." },
      { option: "`Intl.Segmenter` grapheme count", tradeOff: "Matches what a person sees as one character, but is more complex and still not tokens; code points are a clear, documented compromise." },
      { option: "A schema library (Zod)", tradeOff: "Excellent for parsing untrusted input; unnecessary for six strings and a few rules, and it would add a dependency." },
    ],
    exercises: [
      { task: "Make `validatePrompt` warn when the context is empty but the task mentions a table.", hint: "Add a code to the union first, then a check.", solution: "Add `\"no-context\"` to `PromptIssueCode`, then `if (has(\"task\") && !has(\"context\") && /table/i.test(config.task ?? \"\")) issues.push({ code: \"no-context\", severity: \"warning\", … })`. Add a test for both outcomes." },
    ],
    mistakes: [
      { mistake: "Calling a character count a token count", consequence: "Learners plan context budgets on wrong numbers; token counts vary by tokenizer." },
      { mistake: "Throwing on the first invalid section", consequence: "Only one problem is visible at a time, and a thrown error during render breaks the page." },
    ],
    related: [{ label: "Watch the counts in the Experiment", href: `${LAB}#builder` }],
    quiz: [
      { question: "What is `Array.from(\"🙂\").length`?", options: ["1", "2", "4", "It depends on the font"], answer: 0, explanation: "One code point, although `\"🙂\".length` is 2." },
      { question: "Why is no token count shown?", options: ["Token counts depend on a specific tokenizer", "Tokens are always equal to characters", "Tokens are secret", "Counting tokens needs a GPU"], answer: 0, explanation: "Different models split the same text into different numbers of tokens." },
      { question: "A prompt has a task but no output format. What does `validatePrompt` return?", options: ["One warning", "One error", "Nothing", "It throws"], answer: 0, explanation: "The prompt works but leaves the shape of the answer open." },
    ],
  },
  {
    id: "ablation",
    title: "Implementing prompt ablation",
    summary: "Tuples, array destructuring, comparing two prompts",
    objectives: [
      "Return two related arrays as a tuple and destructure them.",
      "Compute the complete and the modified prompt from one configuration.",
      "Explain why excluding an empty component changes nothing.",
    ],
    concept: [
      "An ablation compares the complete prompt with the same prompt minus some components. Both are built by `buildPrompt` from the same configuration: the complete one with nothing excluded, the modified one with the learner's exclusions. Because the function is pure, the comparison isolates exactly the removed components.",
      "The UI also needs to know which sections were removed, to strike them through and explain what they leave open. `partitionSections` splits the complete prompt's sections into kept and removed in one call and returns both as a tuple.",
      "A removed section is only meaningful if it had text. Excluding the SQL example's empty examples component removes nothing, so it is not listed; the two prompts are identical.",
    ],
    code: [{ snippet: "ablate-prompt", caption: "Partitioning sections and comparing prompts" }],
    walkthrough: [
      { snippet: "ablate-prompt", line: "export function partitionSections(config: PromptConfig, excluded: readonly PromptSectionId[]): [PromptSection[], PromptSection[]] {", explanation: "The return type is a tuple: an array of exactly two elements, each with its own type and meaning (kept, then removed)." },
      { snippet: "ablate-prompt", line: "  const [kept, removed] = partitionSections(config, excluded); // array destructuring of the tuple", explanation: "Array destructuring names the tuple's elements by position." },
    ],
    dataFlow: [
      "The learner unticks Include on a component; its id joins `excluded`.",
      "`ablatePrompt` builds the complete prompt (no exclusions) and the modified prompt (with exclusions).",
      "`partitionSections` splits the non-empty sections into kept and removed; only non-empty ones can be removed.",
      "The UI shows both prompts side by side and an explanation for each removed section.",
    ],
    worked: {
      caption: "The Learn lesson's ablation, computed by ablatePrompt",
      rows: [
        { label: "complete", working: "all five non-empty sections", result: `${textStats(withoutConstraints.complete).characters} characters` },
        { label: "modified (without constraints)", working: "four sections", result: `${textStats(withoutConstraints.modified).characters} characters` },
        { label: "removed", working: "sections excluded and non-empty", result: withoutConstraints.removed.map((s) => s.heading).join(", ") },
        { label: "ablatePrompt(SQL_PROMPT, [\"examples\"]).removed", working: "examples is empty", result: `${ablatePrompt(SQL_PROMPT, ["examples"]).removed.length} sections` },
      ],
    },
    concepts: [
      { name: "Tuple types", why: "`[A, B]` is an array with a fixed length and a type per position." },
      { name: "Array destructuring", why: "`const [a, b] = pair` names elements by position; also used to swap values." },
      { name: "Controlled comparison in code", why: "Both prompts come from one config and one function, so the only difference is the exclusion." },
    ],
    complexity: {
      time: "O(n) in the total text length: the prompt is built twice and the sections once.",
      auxiliary: "O(n) for the intermediate section arrays.",
      total: "O(n): two prompts of at most about n characters each, plus the sections.",
      note: "Building twice doubles the constant factor, not the growth rate.",
    },
    alternatives: [
      { option: "Return an object `{ kept, removed }`", tradeOff: "Self-describing names at every use; a tuple is shorter and idiomatic for exactly two results, at the cost of meaning-by-position." },
      { option: "A character-level diff of the two prompts", tradeOff: "Shows any change, but sections are the unit learners reason about; a section comparison is clearer here." },
    ],
    exercises: [
      { task: "Write the ablation that removes both role and output format from the resume preset, and predict how many sections remain.", hint: "The resume preset has five non-empty components.", solution: "`ablatePrompt(resume.config, [\"role\", \"outputFormat\"])`: three sections remain (task, context, constraints); `removed` lists ROLE and OUTPUT FORMAT." },
    ],
    mistakes: [
      { mistake: "Comparing a prompt with one typed from memory", consequence: "Other wording changes sneak in, and the comparison no longer isolates one component." },
      { mistake: "Ablating a component in the latest message only", consequence: "The same text may still be sent in history or the system instruction (see Messages and Roles)." },
    ],
    related: [
      { label: "Ablate components in the Experiment", href: `${LAB}#ablation` },
      { label: "Ablation in the Learn lesson", href: `${LEARN}#ablation` },
    ],
    quiz: [
      { question: "What does `const [kept, removed] = partitionSections(…)` do?", options: ["Names the tuple's two elements by position", "Copies the function", "Creates two empty arrays", "Sorts the sections"], answer: 0, explanation: "Array destructuring assigns elements in order." },
      { question: "Excluding an empty component…", options: ["leaves both prompts identical", "removes a heading", "throws an error", "adds a placeholder"], answer: 0, explanation: "Empty components never appear, so there is nothing to remove." },
    ],
  },
  {
    id: "react-builder",
    title: "The React builder",
    summary: "Controlled inputs, useReducer, derived state, clipboard",
    objectives: [
      "Keep form state in React with controlled inputs.",
      "Model every state change as an action handled by a pure reducer.",
      "Derive the prompt, counts and issues on each render instead of storing them.",
      "Copy text to the clipboard and handle failure.",
    ],
    concept: [
      "The Prompt Builder is a Client Component because it responds to typing. Everything around it, the page frame and the explanations, is a Server Component and ships no JavaScript.",
      "The state is small: the chosen preset, the text of six editors and the excluded ids. Each change is an action, `{ type: \"edit\", id, text }`, `{ type: \"toggle\", id }` and so on, handled by `promptBuilderReducer`, a pure function from (state, action) to new state. Because it has no React in it, it is tested directly like any other function.",
      "Everything else is derived. The assembled prompt, the counts, the issues and the ablation are computed from state on every render by `deriveView`. Storing them in state as well would create two sources of truth that can disagree; computing them is cheap (a few thousand characters at most).",
      "Each textarea is controlled: React passes `value` down and receives every change through `onChange`, so the reducer state is the single source of truth for what the editor shows.",
    ],
    code: [
      { snippet: "builder-state", caption: "State, actions and the reducer" },
      { snippet: "builder-view", caption: "Everything the UI shows, derived from state" },
      { snippet: "prompt-use-reducer", caption: "Connecting the reducer to the component" },
      { snippet: "section-editor", caption: "One controlled editor" },
      { snippet: "CopyButton", caption: "Copying to the clipboard (shared with the code blocks on this page)" },
    ],
    walkthrough: [
      { snippet: "builder-state", line: "export type PromptBuilderAction =", explanation: "A discriminated union of actions: `type` tells TypeScript which other fields exist in each case of the reducer's `switch`." },
      { snippet: "builder-state", line: "      return { ...state, sections: { ...state.sections, [action.id]: action.text } };", explanation: "An immutable update: copy the state, copy the sections, replace one key. `[action.id]` is a computed property name." },
      { snippet: "builder-state", line: "        excluded: state.excluded.includes(action.id) ? state.excluded.filter((id) => id !== action.id) : [...state.excluded, action.id],", explanation: "Toggling without a Set: remove the id with `filter` if present, otherwise append it with spread." },
      { snippet: "prompt-use-reducer", line: '  const [state, dispatch] = useReducer(promptBuilderReducer, "sql", initialPromptState);', explanation: "`useReducer(reducer, initialArg, init)` calls `init(\"sql\")` once to build the initial state; `dispatch` sends actions to the reducer." },
      { snippet: "prompt-use-reducer", line: "  const view = deriveView(state); // derived on every render: never stored, so it can never be stale", explanation: "Derived state: recomputed whenever the component renders, which is exactly when state changes." },
      { snippet: "section-editor", line: "        value={text}", explanation: "Controlled input: the textarea always shows the state's text." },
      { snippet: "section-editor", line: '        onChange={(event) => dispatch({ type: "edit", id, text: event.target.value })}', explanation: "Every keystroke becomes an action; React re-renders with the new state." },
      { snippet: "CopyButton", line: "      await navigator.clipboard.writeText(text);", explanation: "The asynchronous Clipboard API. It needs a secure context (HTTPS or localhost) and may be refused, so it is awaited inside `try`." },
      { snippet: "CopyButton", line: "    } catch {", explanation: "On failure the button says “Copy failed” instead of pretending to succeed." },
    ],
    dataFlow: [
      "A keystroke fires `onChange` on a textarea.",
      "The handler dispatches `{ type: \"edit\", id, text }`; React calls `promptBuilderReducer(state, action)`, which returns new state.",
      "React re-renders `PromptBuilderLab`; `deriveView(state)` rebuilds the prompt, counts, issues and ablation from the new state.",
      "The preview, counters, issue list and comparison render from that view; Copy passes `view.prompt` to the Clipboard API.",
    ],
    worked: {
      caption: "Computed by the reducer and deriveView",
      rows: [
        { label: "deriveView(initialPromptState()).includedCount", working: "SQL preset", result: String(deriveView(initialPromptState()).includedCount) },
        { label: "after toggling constraints: excluded", working: "toggle adds the id", result: JSON.stringify(toggled.excluded) },
        { label: "after toggling: view.removed", working: "constraints had text", result: deriveView(toggled).removed.map((r) => r.section.heading).join(", ") },
        { label: "after toggling: view.issues", working: "task and format still present", result: `${deriveView(toggled).issues.length} issues` },
      ],
    },
    concepts: [
      { name: "Client and Server Components", why: "Only the interactive builder has `\"use client\"`; the page around it renders on the server and ships no JavaScript." },
      { name: "Controlled components", why: "`value` + `onChange`: React state is the single source of truth for an input." },
      { name: "`useReducer`", why: "Centralises transitions in a pure, testable function; better than several `useState` calls when updates depend on each other." },
      { name: "Derived state", why: "Values computed from state during render instead of being stored, so they can never be out of date." },
      { name: "Clipboard API", why: "`navigator.clipboard.writeText` returns a promise; handle rejection." },
      { name: "Immutable updates", why: "Spread copies; React compares references to know what changed." },
    ],
    alternatives: [
      { option: "Several `useState` hooks", tradeOff: "Fine for independent values; here a preset change resets everything at once, which a reducer expresses in one action." },
      { option: "Uncontrolled inputs with `ref`s", tradeOff: "Fewer renders, but the preview could not update live without reading the DOM." },
      { option: "Zustand, Redux or React context", tradeOff: "Useful when distant components share state; this state belongs to one component, so local state is simpler." },
      { option: "`useMemo` around `deriveView`", tradeOff: "Avoids recomputation on unrelated renders, but every render here is caused by a state change, so memoising would add code without saving work." },
    ],
    exercises: [
      { task: "Add an action `{ type: \"clear\"; id }` that empties one component. Write the reducer case and one test.", hint: "It is an edit with empty text.", solution: "`case \"clear\": return { ...state, sections: { ...state.sections, [action.id]: \"\" } };` Test: after clearing task, `deriveView(state).issues[0].code === \"missing-task\"`." },
      { task: "Why would storing `prompt` in state next to `sections` be a bug waiting to happen?", hint: "What must every action now remember to do?", solution: "Every action would have to update both; forgetting once makes the preview disagree with the editors. Deriving it removes the possibility." },
    ],
    mistakes: [
      { mistake: "Mutating state: `state.excluded.push(id)`", consequence: "React may not re-render, and the previous state used for comparisons is corrupted." },
      { mistake: "Making the whole page a Client Component", consequence: "Static explanations ship as JavaScript and hydrate for no benefit." },
      { mistake: "Assuming the clipboard always works", consequence: "In an insecure context or with denied permission the copy silently fails." },
    ],
    related: [{ label: "Use the builder", href: `${LAB}#builder` }],
    quiz: [
      { question: "Where is the assembled prompt stored?", options: ["Nowhere: it is derived from state on each render", "In its own `useState`", "In localStorage", "In the reducer's state"], answer: 0, explanation: "Derived values are computed, never stored." },
      { question: "What makes a textarea controlled?", options: ["`value` from state and `onChange` updating it", "A `ref`", "The `defaultValue` prop", "Being inside a form"], answer: 0, explanation: "React owns the value." },
      { question: "Why is the reducer tested without React?", options: ["It is a pure function of state and action", "React cannot be tested", "It has no logic", "Tests run in the browser"], answer: 0, explanation: "Pure functions need no rendering to test." },
    ],
  },
  {
    id: "unit-testing",
    title: "Unit testing prompt construction",
    summary: "Vitest, describe/it/expect, edge cases",
    objectives: [
      "Write unit tests for pure functions with Vitest.",
      "Choose edge cases: empty, whitespace-only, optional, multi-line, order.",
      "Explain how the same cases run in the browser and in CI.",
    ],
    concept: [
      "Pure functions are the easiest code to test: call with an input, compare the output. The prompt builder's tests cover the cases that broke real prompt code: whitespace-only sections that produced empty headings, sections out of order, Windows line endings, multi-line context, and inputs that must not be mutated.",
      "Tests live next to the code (`prompt-builder.test.ts` beside `prompt-builder.ts`) and run with `npm run test` locally and in CI. The cases under “Tests” in each lesson of this lab are a second copy of the same idea: they call the compiled functions in your browser, and a Vitest file runs the same list.",
      "A good test name states the behaviour, not the implementation: “drops empty, whitespace-only and missing sections” still makes sense after the code is rewritten.",
    ],
    code: [{ snippet: "tests-build-prompt", caption: "The buildPrompt tests from lib/prompting/prompt-builder.test.ts" }],
    walkthrough: [
      { snippet: "tests-build-prompt", line: "    expect(buildPrompt(SQL_PROMPT)).toBe(SQL_TEXT);", explanation: "`toBe` compares with `===`. The expected text is written out in the test file, so any formatting change is caught." },
      { snippet: "tests-build-prompt", line: '  it("drops empty, whitespace-only and missing sections", () => {', explanation: "One behaviour per `it`, named so a failure explains itself." },
    ],
    dataFlow: [
      "`npm run test` starts Vitest, which finds every `*.test.ts` file.",
      "Each `it` calls the real function and asserts with `expect`.",
      "CI runs the same command on every push; a failing test blocks the merge.",
    ],
    worked: {
      caption: "Results of the edge cases, computed now",
      rows: [
        { label: "buildPrompt({})", working: "no sections", result: show(buildPrompt({})) },
        { label: "buildPrompt({ context: \"a\\n\\nb\" })", working: "inner blank line kept", result: show(buildPrompt({ context: "a\n\nb" })) },
        { label: "buildPrompt({ outputFormat: \"F\", task: \"T\" })", working: "fixed order", result: show(buildPrompt({ outputFormat: "F", task: "T" })) },
      ],
    },
    concepts: [
      { name: "Vitest `describe` / `it` / `expect`", why: "Group tests, name behaviours, assert results." },
      { name: "`toBe` versus `toEqual`", why: "`toBe` is identity (`===`); `toEqual` compares structure, for arrays and objects." },
      { name: "Edge cases", why: "Boundaries (empty, maximum length), unusual input (whitespace, `\\r\\n`) and invariants (order, purity)." },
    ],
    alternatives: [
      { option: "Snapshot tests", tradeOff: "Quick to write, but easy to approve blindly; explicit expected strings document intent." },
      { option: "Component tests with React Testing Library", tradeOff: "Test the UI wiring; not installed yet, and the logic is already covered by testing the reducer and pure functions." },
      { option: "End-to-end tests (Playwright)", tradeOff: "Verify real browser behaviour such as clipboard; heavier, and planned for later milestones." },
    ],
    exercises: [
      { task: "Write a test proving that `validatePrompt` never reports `missing-task` for a task of one non-space character.", hint: "Use `toEqual([])` on the codes after adding an output format.", solution: "`expect(validatePrompt({ task: \"x\", outputFormat: \"F\" })).toEqual([])`." },
    ],
    mistakes: [
      { mistake: "Testing only the happy path", consequence: "Whitespace and empty inputs, the common real-world failures, go unnoticed." },
      { mistake: "Computing the expected value with the function under test", consequence: "The test can never fail: it compares the function with itself." },
    ],
    related: [{ label: "The Learn lesson's controlled experiments", href: `${LEARN}#controlled-experiments` }],
    quiz: [
      { question: "Which assertion compares two arrays by content?", options: ["`toEqual`", "`toBe`", "`toBeTruthy`", "`toContain`"], answer: 0, explanation: "`toBe` would compare references." },
      { question: "Why are pure functions easy to test?", options: ["No setup or mocks: input in, output out", "They are short", "They never fail", "Vitest requires them"], answer: 0, explanation: "No hidden state to arrange or clean up." },
    ],
  },
];

export const PF_INTRODUCTION = {
  problem: [
    "The Experiment assembles prompts from six components and compares them. This lab shows the TypeScript and React code that does it, line by line.",
    "Every function shown runs on this page and in the Experiment. Nothing is a simplified copy: snippets are extracted from the source at build time and checked by a test.",
  ],
  build: ["Types for a prompt configuration", "Pure functions that assemble, count, validate and ablate", "A React builder with a reducer and derived state", "Unit tests"],
};
