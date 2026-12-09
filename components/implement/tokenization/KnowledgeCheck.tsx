"use client";

import { useId, useState } from "react";
import { RichText } from "@/components/learn/lesson/RichText";
import type { QuizQuestion } from "@/content/implement/tokenization/lessons";

function Question({ question, number }: { question: QuizQuestion; number: number }) {
  const name = useId();
  const [choice, setChoice] = useState<number | null>(null);
  const [checked, setChecked] = useState(false);
  const correct = choice === question.answer;

  return (
    <fieldset className="flex flex-col gap-2 rounded-xl border border-line bg-canvas/40 p-4">
      <legend className="sr-only">Question {number}</legend>
      <p className="text-sm font-medium text-fg">
        <RichText text={question.question} />
      </p>
      {question.options.map((option, index) => (
        <label
          key={option}
          className={`flex cursor-pointer items-start gap-2 rounded-lg border px-3 py-2 text-sm has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-accent ${
            checked && index === question.answer
              ? "border-emerald-400/60 bg-emerald-400/10"
              : checked && index === choice
                ? "border-amber-300/60 bg-amber-300/10"
                : "border-line hover:bg-canvas"
          }`}
        >
          <input
            type="radio"
            name={name}
            checked={choice === index}
            onChange={() => {
              setChoice(index);
              setChecked(false);
            }}
            className="mt-0.5 size-4 shrink-0 accent-accent focus-visible:outline-none"
          />
          <span className="text-fg">
            <RichText text={option} />
          </span>
        </label>
      ))}
      <div className="flex flex-wrap items-center gap-3">
        <button
          type="button"
          disabled={choice === null}
          onClick={() => setChecked(true)}
          className="rounded-lg border border-line px-3 py-1.5 text-sm font-medium text-fg hover:bg-canvas focus-visible:outline-2 focus-visible:outline-accent disabled:cursor-not-allowed disabled:opacity-50"
        >
          Check answer
        </button>
      </div>
      <div aria-live="polite">
        {checked && (
          <p className={`text-sm leading-6 ${correct ? "text-emerald-300" : "text-amber-200"}`}>
            {correct ? "Correct. " : "Not quite. "}
            <span className="text-muted">
              <RichText text={question.explanation} />
            </span>
          </p>
        )}
      </div>
    </fieldset>
  );
}

export function KnowledgeCheck({ questions }: { questions: readonly QuizQuestion[] }) {
  return (
    <div className="flex flex-col gap-3">
      {questions.map((question, index) => (
        <Question key={question.question} question={question} number={index + 1} />
      ))}
    </div>
  );
}
