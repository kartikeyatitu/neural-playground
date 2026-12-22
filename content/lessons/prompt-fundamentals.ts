import { FIG_ABLATION_CONSTRAINTS, FIG_ANATOMY, FIG_GUARANTEES } from "../prompt-engineering/lesson-figures";
import type { PromptingFigure } from "../prompt-engineering/figure-types";
import type { Lesson, LessonBlock, LessonChapter, LessonSection } from "./types";

/**
 * Learn content for Prompt Engineering · Module 01: Prompt Fundamentals. The running example is
 * the PostgreSQL prompt in content/prompt-engineering/prompt-presets.ts. No model is called
 * anywhere in this module, and no model response is shown: figures compare prompts, never outputs.
 */

const figure = (f: PromptingFigure): LessonBlock => ({ type: "prompting", figure: f });
const LAB = "/learn/prompt-fundamentals/experiment";
const COURSE = "/learn/prompt-fundamentals/implement";

const SECTIONS: readonly LessonSection[] = [
  {
    id: "what-is-a-prompt",
    title: "What a prompt is",
    objective: "Define a prompt as everything the model conditions on, not only the latest request.",
    blocks: [
      {
        type: "paragraph",
        text: "A prompt is the text a language model is given before it starts generating. The model's only job, as Module 08 showed, is to predict a distribution over the next token given every token so far, then pick one and repeat. The prompt is the “so far” at the start: it is the only channel through which you can tell a trained model what you want.",
      },
      {
        type: "paragraph",
        text: "In applications, the prompt is usually more than the sentence a person typed. It can include instructions written by the developer, reference material such as a database schema, earlier turns of a conversation and results returned by tools. The model does not see these as separate things unless the request format marks them; it sees one sequence of tokens. Prompt engineering is the practice of choosing and arranging that text so the most likely continuation is the one you need.",
      },
      {
        type: "callout",
        tone: "note",
        title: "A prompt changes probabilities, not the model",
        text: "Nothing in the prompt changes the model's weights. A better prompt makes the response you want more probable; it cannot make it certain. That single fact explains most of this module, from why examples help to why some rules must be enforced in code.",
      },
    ],
  },
  {
    id: "prompt-to-model",
    title: "How a prompt reaches the model",
    objective: "Trace a prompt through the pipeline built in the LLM Fundamentals modules.",
    blocks: [
      {
        type: "flow",
        caption: "From prompt text to a generated token",
        steps: [
          { label: "Prompt text", kind: "data", detail: "ROLE · TASK · CONTEXT…" },
          { label: "Tokenizer (Module 01)", kind: "process" },
          { label: "Token IDs", kind: "data", detail: "one integer per piece" },
          { label: "Embeddings + positions (02–03)", kind: "process" },
          { label: "Vectors", kind: "data", detail: "[tokens × d]" },
          { label: "Transformer blocks: attention, FFN (04–07)", kind: "process" },
          { label: "Logits", kind: "data", detail: "one score per vocabulary entry" },
          { label: "Decoding (08)", kind: "process" },
          { label: "Next token", kind: "data", detail: "appended; repeat" },
        ],
        note: "Every component of a prompt (role, task, context, constraints, examples, output format) goes through exactly this path. Headings such as ROLE are not special syntax: they are tokens like any others, which the model has learned to treat as structure because such text was common in its training data.",
      },
      {
        type: "list",
        items: [
          "Tokenization decides what the model actually reads. Unusual spellings or long identifiers become many tokens, and every token occupies the context window.",
          "Attention is how a later token can use an earlier instruction: when the model generates SQL, each new token can attend to “read-only” and “salary” in the prompt. Nothing guarantees how strongly it will.",
          "Decoding is why the same prompt can give different outputs: with sampling (temperature, top-p), each run draws from the distribution. Greedy decoding is deterministic in principle (served models can still vary slightly through floating-point and batching effects), and it returns the most probable continuation, not necessarily a correct one.",
        ],
      },
      { type: "related", items: [{ label: "See your text become tokens", href: "/learn/tokenization/experiment", kind: "experiment" }, { label: "Compare decoding strategies", href: "/learn/llm-inference/experiment#strategies", kind: "experiment" }] },
    ],
  },
  {
    id: "anatomy",
    title: "Anatomy of a prompt: the running example",
    objective: "Name the six common prompt components and say what each one contributes.",
    blocks: [
      {
        type: "paragraph",
        text: "This module uses one prompt throughout. It asks for a SQL query, which makes it easy to say precisely what a good answer is: a single read-only PostgreSQL query over a known table that never returns salaries.",
      },
      figure(FIG_ANATOMY),
      {
        type: "paragraph",
        text: "These six components are a useful checklist, not a required format. Many good prompts are a single sentence; others are pages of context. What matters is that each piece of information the model needs is present and unambiguous. Writing them as labelled sections, as here, also makes them easy to change one at a time.",
      },
    ],
  },
  {
    id: "role",
    title: "Role prompting",
    objective: "Explain what a role adds, and what it cannot add.",
    blocks: [
      {
        type: "paragraph",
        text: "A role such as “You are a PostgreSQL expert” sets a perspective. It shifts the vocabulary, conventions and level of detail toward text written from that perspective: here, PostgreSQL syntax rather than MySQL's, standard quoting, and idiomatic queries.",
      },
      {
        type: "callout",
        tone: "caution",
        title: "A role does not add knowledge",
        text: "Calling the model an expert does not give it facts it lacks. It cannot know your schema because it is told it is a database expert; that is what the context is for. Treat a role as a tone-and-convention setting, and never as a substitute for information or for rules.",
      },
    ],
  },
  {
    id: "task",
    title: "Task instructions",
    objective: "Write a task that states one concrete outcome.",
    blocks: [
      {
        type: "paragraph",
        text: "The task says what to produce: “Retrieve employees in Engineering.” It is the only required component; everything else narrows how the task may be satisfied. A good task names a concrete outcome rather than a topic (“write a query that…” rather than “SQL for employees”), and asks for one thing at a time. When a task contains several steps, later modules split it into a chain of prompts.",
      },
      {
        type: "paragraph",
        text: "Notice what the task leaves open on its own: which table, which columns, whether `department` is stored as `'Engineering'` or `'engineering'`. Each of the remaining components closes some of these gaps.",
      },
    ],
  },
  {
    id: "context",
    title: "Context",
    objective: "Distinguish information the model can know from information only you can supply.",
    blocks: [
      {
        type: "paragraph",
        text: "Context is the material the model needs but cannot know: your schema, a document, a policy, the current date. `Table: employees(id, name, department, salary)` is the only place the real table and column names appear. Without it, the model can only produce plausible names, which is exactly how confident but wrong queries are written.",
      },
      {
        type: "paragraph",
        text: "Context is also where most of a prompt's length usually goes, and choosing it well (what to include, in what order, how much) is a discipline of its own, covered below as context engineering.",
      },
    ],
  },
  {
    id: "constraints",
    title: "Constraints",
    objective: "Use constraints to rule out answers that would otherwise satisfy the task.",
    blocks: [
      {
        type: "paragraph",
        text: "A constraint removes valid-looking answers. `SELECT * FROM employees WHERE department = 'Engineering'` satisfies the task perfectly, and returns salaries. “Do not retrieve salary information” rules it out; “Generate only read-only SQL” rules out statements that change data.",
      },
      {
        type: "paragraph",
        text: "State constraints positively and specifically where you can (“select only id, name and department” is harder to misread than “no sensitive columns”), and remember that they are requests. The section on guarantees below explains why the salary rule must also be enforced outside the prompt.",
      },
    ],
  },
  {
    id: "examples",
    title: "Examples",
    objective: "Explain how input–output examples demonstrate a format.",
    blocks: [
      {
        type: "paragraph",
        text: "An example pairs an input with the exact output you want. It demonstrates format, naming and edge cases more precisely than a description can: one example of `Category: bug` shows lowercase, the label prefix and no explanation all at once. The Experiment's ticket-classification preset includes one.",
      },
      {
        type: "callout",
        tone: "caution",
        title: "Examples are copied, including their accidents",
        text: "Models tend to imitate examples closely: their length, wording and even their particular values. An example that always uses the same department, or always returns three rows, can bias every answer. Choose examples that vary in the ways real inputs vary. The Prompting Techniques module covers selecting and ordering examples.",
      },
    ],
  },
  {
    id: "output-format",
    title: "Output formats",
    objective: "Specify an output format that a person or a program can rely on.",
    blocks: [
      {
        type: "paragraph",
        text: "The output format fixes the shape of the reply. “Return only SQL” means a program can pass the reply straight to a SQL parser without first cutting away an explanation or a Markdown code fence. For structured data, the format is usually a JSON shape with named keys, as in the Experiment's resume preset.",
      },
      {
        type: "paragraph",
        text: "A format instruction makes the requested shape very likely, but a program reading the reply must still check it: parse the SQL, parse the JSON, reject anything else. Providers also offer structured-output features that constrain decoding to a schema; the Structured Outputs module covers them.",
      },
    ],
  },
  {
    id: "zero-shot",
    title: "Zero-shot prompting",
    objective: "Recognise a zero-shot prompt and decide when to add examples.",
    blocks: [
      {
        type: "paragraph",
        text: "The running example is zero-shot: it contains instructions but no examples, and relies on the model's training to map the description to an answer. Zero-shot prompts are short and easy to maintain, and for common tasks such as writing a simple query they often suffice.",
      },
      {
        type: "table",
        caption: "Zero-shot or with examples",
        columns: ["Situation", "Start with"],
        rows: [
          ["A common task with a well-known output (a simple SQL query, a summary)", "Zero-shot"],
          ["An unusual or house-specific format, naming or labels", "Examples"],
          ["Edge cases that a description struggles to pin down", "Examples covering those cases"],
          ["Very long context already near the limit", "Zero-shot, or one short example"],
        ],
      },
      {
        type: "paragraph",
        text: "Prompts with one or a few examples are called one-shot and few-shot prompts. They belong to the Prompting Techniques module; this module only needs the distinction.",
      },
    ],
  },
  {
    id: "prompt-vs-context-engineering",
    title: "Prompt engineering versus context engineering",
    objective: "Distinguish writing instructions from assembling what the model sees.",
    blocks: [
      {
        type: "definitions",
        items: [
          { term: "Prompt engineering", definition: "Writing and refining the instructions: the role, task, constraints, examples and output format, and how they are worded." },
          { term: "Context engineering", definition: "Deciding everything that goes into the model's context window for a request: which documents, which conversation turns, which tool results, in what order and how much, often assembled by code at run time." },
        ],
      },
      {
        type: "paragraph",
        text: "In a small playground the two overlap: you type the schema yourself. In an application, the schema might be fetched for whichever database the user picked, the conversation trimmed to fit, and search results inserted. The instructions can be perfect and the answer still wrong because the context was missing, stale or crowded out. The Context Engineering module is about that second job.",
      },
    ],
  },
  {
    id: "instructions-vs-guarantees",
    title: "Instructions versus programmatic guarantees",
    objective: "Decide which rules can stay in the prompt and which must be enforced in code.",
    blocks: [
      {
        type: "paragraph",
        text: "“Generate only read-only SQL” is an instruction. It makes a write statement unlikely. It does not make one impossible: a model can misread the request, follow a conflicting instruction hidden in user input, or simply make a mistake. If running a `DELETE` would be unacceptable, the prompt is the wrong place to prevent it.",
      },
      figure(FIG_GUARANTEES),
      {
        type: "list",
        items: [
          "Keep in the prompt whatever improves quality: style, conventions, preferred columns, the output shape.",
          "Enforce in code whatever must never happen: writes, access to restricted columns, unbounded queries. Use a database role with read-only grants, parse and check the generated SQL, add timeouts and row limits.",
          "Do both for important rules. The prompt makes violations rare, so the checks rarely fire; the checks make violations harmless when the prompt fails.",
        ],
      },
      {
        type: "callout",
        tone: "caution",
        title: "Never execute model output without checks",
        text: "This course never runs generated SQL, and an application should not either until it has been parsed, validated against an allowlist and executed with the least privilege possible. The Security and Reliability module returns to this, including prompt injection.",
      },
    ],
  },
  {
    id: "ablation",
    title: "Prompt ablation experiments",
    objective: "Remove one component at a time to learn what it contributes.",
    blocks: [
      {
        type: "paragraph",
        text: "An ablation removes one part of a system and measures what changes. For prompts, it answers “does this component matter?” with evidence instead of intuition. Remove the constraints, and you can see exactly which answers the prompt no longer rules out.",
      },
      figure(FIG_ABLATION_CONSTRAINTS),
      {
        type: "paragraph",
        text: "The figure shows the first half of an ablation: what the prompt no longer says. The second half is measurement: running both prompts many times under the same conditions and counting outcomes, such as how often salaries appear. This course does not call models, so the Experiment lets you build and compare the prompts; measuring is the subject of the Evaluations module.",
      },
      {
        type: "callout",
        tone: "note",
        title: "Removing text from one message does not remove it from the conversation",
        text: "In a chat, deleting the constraint from your latest message changes nothing if the same constraint is in an earlier message that is still sent as history, or in a system instruction. A valid ablation removes the component from everything the model receives in that request. The Messages and Roles module shows how history is sent.",
      },
      { type: "related", items: [{ label: "Ablate components in the Prompt Builder", href: `${LAB}#ablation`, kind: "experiment" }, { label: "Implement ablation", href: `${COURSE}#ablation`, kind: "implement" }] },
    ],
  },
  {
    id: "controlled-experiments",
    title: "Controlled versus uncontrolled experiments",
    objective: "List what must be held fixed for a prompt comparison to mean anything.",
    blocks: [
      {
        type: "paragraph",
        text: "Comparing two prompts is only informative if the prompt is the only thing that changed. Trying a prompt once in a chat app, then trying a variant the next day, changes many things at once.",
      },
      {
        type: "table",
        caption: "What to hold fixed when comparing prompts",
        columns: ["Factor", "Controlled", "Uncontrolled"],
        rows: [
          ["Model", "The same model and version identifier", "“The chat app”, whose model may change"],
          ["Sampling", "Fixed temperature, top-p and, where offered, a seed", "Defaults you cannot see"],
          ["Other instructions", "The same system and developer instructions", "Hidden instructions added by an app"],
          ["History", "The same conversation history, or none", "A different chat each time"],
          ["Tools and retrieval", "The same tools and documents", "Whatever the app retrieved that day"],
          ["Repetitions", "Many runs per prompt, counted", "One run, remembered"],
          ["Judgement", "Criteria written down before looking", "“This one looks better”"],
        ],
      },
      {
        type: "paragraph",
        text: "Even a controlled comparison is a sample: with sampling enabled, two runs of the same prompt differ, so a difference between two single runs may be noise. Some providers do not guarantee identical outputs even with the same seed. The Evaluations module turns these rules into a repeatable test suite.",
      },
    ],
  },
  {
    id: "check",
    title: "Check your understanding",
    blocks: [
      {
        type: "check",
        questions: [
          {
            question: "Which component is the only source of the real column names in the running example?",
            options: ["Context", "Role", "Task", "Output format"],
            answer: 0,
            explanation: "`Table: employees(id, name, department, salary)` is in the context. Without it, column names would be guessed.",
          },
          {
            question: "The constraints are removed and the model is asked again. Which answer does the prompt now permit that it ruled out before?",
            options: ["`SELECT * FROM employees WHERE department = 'Engineering'`", "A query in MySQL syntax", "An answer with an explanation", "Nothing changes"],
            answer: 0,
            explanation: "`SELECT *` returns the salary column, which only the constraint excluded. MySQL syntax is still ruled out by the role, and explanations by the output format.",
          },
          {
            question: "What does “You are a PostgreSQL expert” add?",
            options: ["A perspective and conventions, such as PostgreSQL syntax", "Knowledge of your schema", "A guarantee that the SQL is correct", "Permission to run queries"],
            answer: 0,
            explanation: "A role shifts style and conventions. It adds no facts and no guarantees.",
          },
          {
            question: "Running generated SQL must never modify data. Where should that rule live?",
            options: ["In the prompt and in code: a read-only database role and SQL validation", "In the prompt only, stated firmly", "In the output format", "In an example"],
            answer: 0,
            explanation: "A prompt makes writes unlikely; a read-only role and validation make them impossible. Use both.",
          },
          {
            question: "Is the running example zero-shot?",
            options: ["Yes: it has instructions but no examples", "No: it has a role", "No: it has context", "Only if temperature is 0"],
            answer: 0,
            explanation: "Zero-shot means no input–output examples. Role, context and constraints do not change that.",
          },
          {
            question: "You delete the salary constraint from your latest chat message, but the answer still excludes salaries. Why might that be?",
            options: [
              "The same constraint is still in earlier history or the system instruction, so it was never removed",
              "Models ignore deleted text automatically",
              "The constraint is stored in the model's weights",
              "The output format implies it",
            ],
            answer: 0,
            explanation: "An ablation must remove the component from everything the request contains, including history and system instructions.",
          },
          {
            question: "Which comparison is controlled?",
            options: [
              "Both prompts, the same model version and settings, 50 runs each, outcomes counted",
              "Prompt A in a chat app today, prompt B tomorrow",
              "Prompt A at temperature 1, prompt B at temperature 0",
              "One run of each prompt, judged by eye",
            ],
            answer: 0,
            explanation: "Only the prompt differs, and repeated runs separate the effect from sampling noise.",
          },
        ],
      },
    ],
  },
];

const CHAPTERS: readonly LessonChapter[] = [
  { title: "What a prompt is", sectionIds: ["what-is-a-prompt", "prompt-to-model", "anatomy"] },
  { title: "The six components", sectionIds: ["role", "task", "context", "constraints", "examples", "output-format", "zero-shot"] },
  { title: "Limits and experiments", sectionIds: ["prompt-vs-context-engineering", "instructions-vs-guarantees", "ablation", "controlled-experiments", "check"] },
];

export const promptFundamentalsLesson: Lesson = {
  moduleId: "prompt-fundamentals",
  sections: SECTIONS,
  chapters: CHAPTERS,
  summary: [
    "A prompt is everything the model conditions on: instructions, context, history and tool results, read as one sequence of tokens.",
    "A prompt travels the same path as any text: tokenizer, embeddings, Transformer blocks, logits, decoding. It changes probabilities, never the model.",
    "Role sets perspective, task states the outcome, context supplies facts, constraints rule answers out, examples demonstrate, output format fixes the shape.",
    "A zero-shot prompt has instructions but no examples; add examples for unusual formats and edge cases.",
    "Prompt engineering writes the instructions; context engineering decides everything else the model sees.",
    "Instructions make behaviour likely; only application code (read-only roles, validation) makes it guaranteed.",
    "An ablation removes one component from everything the model receives, and compares outcomes under controlled, repeated conditions.",
  ],
};
