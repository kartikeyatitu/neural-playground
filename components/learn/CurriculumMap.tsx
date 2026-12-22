import Link from "next/link";
import { TONES } from "@/components/llm/tones";
import { MAP_ARCHITECTURES, MAP_BLOCK, MAP_BLOCK_MODULES, MAP_INPUT, MAP_LOOP, MAP_OUTPUT, MAP_TRAINING, type MapStep } from "@/content/curriculum-map";
import { moduleHref, requireModule } from "@/content/module-registry";
import type { ModuleId } from "@/content/modules";

/**
 * Where every module sits in a decoder-only language model at inference time. A Server Component:
 * plain HTML and CSS, no client JavaScript. Each part names its role in text (colour is only a
 * second cue) and links to the modules that teach it.
 */

function ModuleLinks({ modules }: { modules: readonly ModuleId[] }) {
  if (modules.length === 0) return null;
  return (
    <span className="flex flex-wrap gap-1">
      {modules.map((id) => {
        const learningModule = requireModule(id);
        return (
          <Link
            key={id}
            href={moduleHref(id)}
            className="rounded-md border border-line px-1.5 py-0.5 font-mono text-[11px] text-muted hover:border-accent hover:text-fg focus-visible:outline-2 focus-visible:outline-accent"
          >
            <span aria-hidden="true">{String(learningModule.groupOrder).padStart(2, "0")} </span>
            {learningModule.title}
          </Link>
        );
      })}
    </span>
  );
}

function Step({ step }: { step: MapStep }) {
  const tone = TONES[step.tone];
  if (step.compact) {
    return (
      <li className={`rounded-lg border-l-4 bg-canvas/30 px-3 py-1 text-sm ${tone.border}`}>
        <span className={`font-medium ${tone.text}`}>{step.label}</span> <span className="text-muted">· {step.detail}</span>
      </li>
    );
  }
  return (
    <li className={`flex flex-col gap-1 rounded-xl border-l-4 bg-canvas/50 px-3 py-2 ${tone.border}`}>
      <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
        <span className={`font-medium ${tone.text}`}>{step.label}</span>
        {step.shape && <span className="font-mono text-xs text-muted">{step.shape}</span>}
      </div>
      <p className="text-sm leading-5 text-muted">{step.detail}</p>
      <ModuleLinks modules={step.modules} />
    </li>
  );
}

const Arrow = () => (
  <li aria-hidden="true" className="flex justify-center text-xs leading-3 text-muted">
    ↓
  </li>
);

function Steps({ steps, label }: { steps: readonly MapStep[]; label: string }) {
  return (
    <ol className="flex flex-col gap-1" aria-label={label}>
      {steps.flatMap((step, i) => [i > 0 ? <Arrow key={`a${i}`} /> : null, <Step key={i} step={step} />])}
    </ol>
  );
}

export function CurriculumMap() {
  return (
    <section aria-labelledby="curriculum-map-heading" className="flex flex-col gap-4 rounded-2xl bg-surface p-4 sm:p-6">
      <header className="flex flex-col gap-1">
        <h2 id="curriculum-map-heading" className="text-xl font-semibold text-fg">
          How the modules fit together
        </h2>
        <p className="max-w-3xl text-sm text-muted">
          One decoder-only language model generating text, from raw input to the next token. Each part links to the module that teaches it.
        </p>
      </header>

      <div className="grid gap-6 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <div className="flex flex-col gap-1">
          <Steps steps={MAP_INPUT} label="From text to vectors" />
          <p aria-hidden="true" className="text-center text-xs leading-3 text-muted">↓</p>
          <div className="rounded-2xl border-2 border-dashed border-line p-3">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
              <span className="font-medium text-fg">
                Transformer block <span className="text-xs font-normal text-muted">(Pre-LN order)</span>
              </span>
              <span className="flex flex-wrap items-center gap-2">
                <ModuleLinks modules={MAP_BLOCK_MODULES} />
                <span className="rounded-md bg-line px-2 py-0.5 font-mono text-xs text-fg">repeated × N layers</span>
              </span>
            </div>
            <Steps steps={MAP_BLOCK} label="Inside one Transformer block (Pre-LN)" />
          </div>
          <p aria-hidden="true" className="text-center text-xs leading-3 text-muted">↓</p>
          <Steps steps={MAP_OUTPUT} label="From vectors to the next token" />
          <div className={`mt-2 rounded-xl border border-dashed px-3 py-2 ${TONES.cache.border}`}>
            <p className={`font-medium ${TONES.cache.text}`}>
              <span aria-hidden="true">↺ </span>
              {MAP_LOOP.label}
            </p>
            <p className="text-sm leading-6 text-muted">{MAP_LOOP.detail}</p>
            <ModuleLinks modules={MAP_LOOP.modules} />
          </div>
        </div>

        <div className="flex flex-col gap-4">
          <aside aria-labelledby="map-architectures" className="flex flex-col gap-2 rounded-xl border border-line p-3">
            <h3 id="map-architectures" className="font-medium text-fg">
              {MAP_ARCHITECTURES.title}
            </h3>
            <ul className="flex flex-col gap-2 text-sm">
              {MAP_ARCHITECTURES.items.map((item) => (
                <li key={item.label}>
                  <span className="text-fg">{item.label}.</span> <span className="text-muted">{item.detail}</span>
                </li>
              ))}
            </ul>
            <ModuleLinks modules={MAP_ARCHITECTURES.modules} />
          </aside>
          <aside aria-labelledby="map-training" className="flex flex-col gap-2 rounded-xl border border-line p-3">
            <h3 id="map-training" className="font-medium text-fg">
              {MAP_TRAINING.title}
            </h3>
            <ul className="flex flex-col gap-2 text-sm">
              {MAP_TRAINING.items.map((item) => (
                <li key={item.label}>
                  <span className="text-fg">{item.label}.</span> <span className="text-muted">{item.detail}</span>
                </li>
              ))}
            </ul>
          </aside>
          <aside aria-label="Colour key" className="flex flex-col gap-1.5 rounded-xl border border-line p-3 text-xs text-muted">
            <p className="text-fg">Colour key (each part is also named)</p>
            <ul className="grid grid-cols-2 gap-1">
              {(
                [
                  ["input", "Input and embeddings"],
                  ["attention", "Attention"],
                  ["norm", "Normalisation"],
                  ["residual", "Residual connection"],
                  ["ffn", "Feed-forward network"],
                  ["logits", "Logits"],
                  ["output", "Chosen token"],
                  ["cache", "Generation loop / KV cache"],
                ] as const
              ).map(([tone, label]) => (
                <li key={tone} className="flex items-center gap-1.5">
                  <span aria-hidden="true" className={`h-3 w-1 rounded-sm border-l-4 ${TONES[tone].border}`} />
                  {label}
                </li>
              ))}
            </ul>
          </aside>
        </div>
      </div>
    </section>
  );
}
