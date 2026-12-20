"use client";

import { useMemo, type Dispatch, type ReactNode } from "react";
import { MatrixEditor } from "@/components/experiments/self-attention/MatrixEditor";
import { ComputeError, ResetButton } from "@/components/experiments/self-attention/controls";
import { columnLabels, tokenLabels } from "@/components/experiments/self-attention/matrix-edit";
import { NumberField } from "@/components/experiments/shared/NumberField";
import { VectorEditor } from "@/components/experiments/positional-encoding/ui";
import { Badge, Panel } from "@/components/experiments/tokenization/Panel";
import { Insight, StatList } from "@/components/experiments/tokenization/lab-ui";
import { number, OptionGroup, PresetPicker, StageRail, TokenArcs } from "@/components/experiments/multi-head-attention/lab-ui";
import { TONES, VectorRow } from "@/components/llm/LlmFigureSwitch";
import { headStyle } from "@/components/multi-head/palette";
import { GroupedTensor, MathText, MiniMatrix, Scroll, ToggleGroup } from "@/components/multi-head/ui";
import { ACTIVATION_PRESETS, NORM_PRESETS, WEIGHT_SETS } from "@/content/experiments/transformer-blocks/presets";
import type { TensorData } from "@/content/lessons/types";
import { ACTIVATIONS } from "@/lib/transformer/activations";
import type { TransformerBlockResult } from "@/lib/transformer/block";
import {
  ACTIVATION_CURVES,
  BLOCK_STAGES,
  EPSILONS,
  MAX_LAB_BLOCKS,
  activationView,
  compareView,
  ffnView,
  normView,
  residualView,
  stackView,
  stageTensors,
  type ActivationAction,
  type ActivationState,
  type BlockSettings,
  type BlockSettingsAction,
  type CompareAction,
  type CompareState,
  type FfnAction,
  type FfnState,
  type NormAction,
  type NormState,
  type ResidualAction,
  type ResidualState,
  type StackAction,
  type StackState,
} from "./state";

const D4 = columnLabels(4, "d");
const tensor = (name: string, values: readonly (readonly number[])[], rows: readonly string[], cols: readonly string[], digits = 3): TensorData => ({ name, values, rowLabels: rows, columnLabels: cols, digits });
const ACTIVATION_OPTIONS = ACTIVATIONS.map((a) => ({ value: a.name, label: a.label }));

// ── 1. Activations ──────────────────────────────────────────────────────────────

function ActivationChart({ points, selected }: { points: readonly { x: number; relu: number; gelu: number; silu: number }[]; selected: number }) {
  const W = 380;
  const H = 230;
  const { xs } = ACTIVATION_CURVES;
  const px = (x: number) => 24 + ((x + 10) / 20) * (W - 40);
  const py = (y: number) => H - 24 - ((y + 1) / 11) * (H - 40);
  const curves = [
    { label: "ReLU", ys: ACTIVATION_CURVES.relu, hex: TONES.muted.hex, dash: "4 4" },
    { label: "GELU", ys: ACTIVATION_CURVES.gelu, hex: TONES.attention.hex, dash: undefined },
    { label: "SiLU", ys: ACTIVATION_CURVES.silu, hex: TONES.ffn.hex, dash: undefined },
  ];
  const sel = points[selected];
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full" style={{ maxWidth: W * 1.4 }} role="img" aria-label={`ReLU, GELU and SiLU from −10 to 10; your inputs marked${sel ? `; selected x = ${number(sel.x)}: ReLU ${number(sel.relu, 3)}, GELU ${number(sel.gelu, 3)}, SiLU ${number(sel.silu, 3)}` : ""}`}>
      <line x1={px(-10)} x2={px(10)} y1={py(0)} y2={py(0)} stroke="#475569" />
      <line x1={px(0)} x2={px(0)} y1={py(-1)} y2={py(10)} stroke="#475569" />
      <text x={px(10)} y={py(0) + 14} textAnchor="end" className="fill-muted font-mono text-[12px]">
        10
      </text>
      <text x={px(-10)} y={py(0) + 14} className="fill-muted font-mono text-[12px]">
        −10
      </text>
      {curves.map((c) => (
        <polyline key={c.label} points={xs.map((x, i) => `${px(x).toFixed(1)},${py(c.ys[i] ?? 0).toFixed(1)}`).join(" ")} fill="none" stroke={c.hex} strokeWidth={2} strokeDasharray={c.dash} />
      ))}
      {points.map((p, i) => (
        <g key={i} opacity={i === selected ? 1 : 0.45}>
          <circle cx={px(p.x)} cy={py(p.gelu)} r={i === selected ? 5 : 3} fill={TONES.attention.hex} />
          <circle cx={px(p.x)} cy={py(p.silu)} r={i === selected ? 5 : 3} fill={TONES.ffn.hex} />
        </g>
      ))}
    </svg>
  );
}

export function ActivationsExplorer({ state, dispatch }: { state: ActivationState; dispatch: Dispatch<ActivationAction> }) {
  const rows = useMemo(() => activationView(state), [state]);
  return (
    <div className="flex flex-col gap-6">
      <Panel title="1. Inputs" headingId="tb-act-inputs" description="Type up to eight pre-activation values (from −9.99 to 9.99), as they might appear inside an FFN's hidden layer.">
        <PresetPicker presets={ACTIVATION_PRESETS} current={state.preset} onSelect={(id) => dispatch({ type: "preset", id })} />
        <div className="flex flex-wrap gap-1.5">
          {state.values.map((v, i) => (
            <NumberField key={i} label={`Input ${i + 1}`} value={v} onInput={(raw) => dispatch({ type: "edit", index: i, raw })} />
          ))}
        </div>
        <ResetButton onReset={() => dispatch({ type: "reset" })} />
      </Panel>
      <Panel title="2. Four activations, side by side" headingId="tb-act-table" description="Every value is computed by lib/transformer/activations. Pick a row to mark it on the chart.">
        <Scroll label="Activation values">
          <table className="w-max border-collapse text-right font-mono text-xs">
            <thead>
              <tr className="text-muted">
                {["x", "ReLU", "GELU (exact)", "GELU (tanh)", "tanh − exact", "SiLU"].map((h) => (
                  <th key={h} scope="col" className="px-2 py-1 font-normal">
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((r, i) => (
                <tr key={i} className={`border-t border-line ${i === state.selected ? "bg-accent/15" : ""}`}>
                  <th scope="row" className="px-2 py-1 font-normal">
                    <button type="button" aria-pressed={i === state.selected} onClick={() => dispatch({ type: "select", index: i })} className="rounded px-1 text-fg hover:bg-canvas focus-visible:outline-2 focus-visible:outline-accent">
                      {number(r.x)}
                    </button>
                  </th>
                  <td className="px-2 py-1 text-slate-300">{number(r.relu, 4)}</td>
                  <td className="px-2 py-1 text-sky-300">{number(r.gelu, 4)}</td>
                  <td className="px-2 py-1 text-rose-300">{number(r.geluTanh, 4)}</td>
                  <td className="px-2 py-1 text-muted">{(r.geluTanh - r.gelu).toExponential(1)}</td>
                  <td className="px-2 py-1 text-violet-300">{number(r.silu, 4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Scroll>
        <ActivationChart points={rows} selected={state.selected} />
        <Insight title="What to notice">
          For large positive x all three return ≈ x; for large negative x, ≈ 0. They differ near 0: ReLU cuts sharply, GELU and SiLU bend smoothly and dip slightly below 0. The tanh formula
          approximates exact GELU to within 0.0005, so the last-but-one column is tiny but not zero.
        </Insight>
      </Panel>
    </div>
  );
}

// ── 2. FFN and SwiGLU ───────────────────────────────────────────────────────────

export function FfnExplorer({ state, dispatch }: { state: FfnState; dispatch: Dispatch<FfnAction> }) {
  const view = useMemo(() => ffnView(state), [state]);
  const tokens = tokenLabels(state.x.length);
  const width = view.ok ? (view.value.hidden[0]?.length ?? 8) : 8;
  const hiddenCols = columnLabels(width, "h");
  return (
    <div className="flex flex-col gap-6">
      <Panel title="1. Network and input" headingId="tb-ffn-config" aside={<Badge>{state.weights === "lesson" ? "Hand-made weights" : "Synthetic weights"}</Badge>} description={<MathText text={WEIGHT_SETS.find((w) => w.value === state.weights)?.description ?? ""} />}>
        <div className="flex flex-wrap gap-x-6 gap-y-3">
          <OptionGroup label="Network" options={[{ value: "standard", label: "Standard FFN" }, { value: "swiglu", label: "SwiGLU" }]} value={state.kind} onChange={(kind) => dispatch({ type: "kind", kind })} />
          {state.kind === "standard" && <OptionGroup label="Activation" options={ACTIVATION_OPTIONS} value={state.activation} onChange={(activation) => dispatch({ type: "activation", activation })} />}
          <OptionGroup label="Weights" options={WEIGHT_SETS.map((w) => ({ value: w.value, label: w.label }))} value={state.weights} onChange={(weights) => dispatch({ type: "weights", weights })} />
        </div>
        <MatrixEditor name="x" rowLabels={tokens} columnLabels={D4} values={state.x} onInput={(row, column, raw) => dispatch({ type: "edit", row, column, raw })} />
        <ResetButton onReset={() => dispatch({ type: "reset" })} />
      </Panel>
      {!view.ok ? (
        <ComputeError message={view.message} />
      ) : (
        <Panel title={state.kind === "swiglu" ? "2. SwiGLU: gate, up, product, down" : "2. Expand, activate, project"} headingId="tb-ffn-steps" description={<MathText text={state.kind === "swiglu" ? "SiLU(x·W_gate) ⊙ (x·W_up), then ·W_down. d_ff = " + width : `act(x·W₁ + b₁)·W₂ + b₂ with d_ff = ${width}.`} />}>
          <Scroll label="The network's tensors">
            <div className="flex w-max items-start gap-4">
              <GroupedTensor tensor={tensor("x", state.x, tokens, D4)} highlightRow={state.token} />
              <GroupedTensor tensor={tensor(state.kind === "swiglu" ? "gate = x·W_gate" : "x·W₁", view.value.hidden, tokens, hiddenCols)} nameClass={TONES.ffn.text} highlightRow={state.token} />
              <GroupedTensor tensor={tensor(state.kind === "swiglu" ? "SiLU(gate)" : `${ACTIVATIONS.find((a) => a.name === state.activation)?.label}(·)`, view.value.activated, tokens, hiddenCols)} nameClass={TONES.ffn.text} highlightRow={state.token} />
              {view.value.up && <GroupedTensor tensor={tensor("up = x·W_up", view.value.up, tokens, hiddenCols)} nameClass={TONES.attention.text} highlightRow={state.token} />}
              {view.value.gated && <GroupedTensor tensor={tensor("SiLU(gate) ⊙ up", view.value.gated, tokens, hiddenCols)} nameClass={TONES.ffn.text} highlightRow={state.token} />}
              <GroupedTensor tensor={tensor("FFN(x)", view.value.output, tokens, D4)} nameClass={TONES.output.text} highlightRow={state.token} />
            </div>
          </Scroll>
          <ToggleGroup label="Token" options={tokens.map((t, i) => ({ label: t, value: i }))} value={state.token} onChange={(token) => dispatch({ type: "token", token })} />
          <VectorRow
            features={hiddenCols}
            vectors={[
              { name: state.kind === "swiglu" ? "gate" : "pre-activation", values: view.value.hidden[state.token] ?? [], tone: "ffn" },
              { name: state.kind === "swiglu" ? "SiLU(gate) ⊙ up" : "activated", values: (view.value.gated ?? view.value.activated)[state.token] ?? [], tone: "ffn" },
            ]}
            operators={["→"]}
          />
          <VectorRow features={D4} vectors={[{ name: `x (${tokens[state.token]})`, values: state.x[state.token] ?? [], tone: "input" }, { name: "FFN(x)", values: view.value.output[state.token] ?? [], tone: "output" }]} operators={["→"]} />
          <Insight title="Per token, always">
            Each row goes through the network separately: change one token and only its row of every matrix changes. The hidden layer is wider than d_model, so the nonlinearity has room to
            separate features before the projection compresses them again.
          </Insight>
        </Panel>
      )}
    </div>
  );
}

// ── 3. Residual connections ─────────────────────────────────────────────────────

export function ResidualExplorer({ state, dispatch }: { state: ResidualState; dispatch: Dispatch<ResidualAction> }) {
  const view = useMemo(() => residualView(state), [state]);
  return (
    <div className="flex flex-col gap-6">
      <Panel title="1. Input and update" headingId="tb-res-inputs" description="x is the residual stream; f(x) is what a sub-layer computes. Type the update yourself, or take the lesson FFN's output for x.">
        <div className="flex flex-wrap gap-6">
          <VectorEditor name="x" values={state.x} tone="a" onInput={(index, raw) => dispatch({ type: "editX", index, raw })} />
          {state.source === "typed" && <VectorEditor name="f(x)" values={state.update} tone="b" onInput={(index, raw) => dispatch({ type: "editUpdate", index, raw })} />}
        </div>
        <div className="flex flex-wrap gap-x-6 gap-y-3">
          <OptionGroup label="Sub-layer output" options={[{ value: "typed", label: "Typed" }, { value: "ffn", label: "Lesson FFN of x" }]} value={state.source} onChange={(source) => dispatch({ type: "source", source })} />
          <OptionGroup label="Update scale α (y = x + α·f(x))" options={[0, 0.5, 1, 2].map((v) => ({ value: v, label: String(v) }))} value={state.scale} onChange={(scale) => dispatch({ type: "scale", scale })} />
        </div>
        <ResetButton onReset={() => dispatch({ type: "reset" })} />
      </Panel>
      {!view.ok ? (
        <ComputeError message={view.message} />
      ) : (
        <Panel title="2. x + α·f(x)" headingId="tb-res-sum" description="Original, transformed and combined vectors on one scale.">
          <VectorRow
            features={D4}
            vectors={[
              { name: "x", values: view.value.x, tone: "input" },
              { name: "α·f(x)", values: view.value.scaled, tone: "ffn" },
              { name: "y = x + α·f(x)", values: view.value.output, tone: "residual" },
            ]}
            operators={["+", "="]}
          />
          <StatList label="Change" stats={[{ label: "‖α·f(x)‖ / ‖x‖", value: number(view.value.relativeChange, 3), hint: "how much the sub-layer changed the stream" }]} />
          <Insight title="Why add instead of replace?">
            With α = 0 the block passes x through unchanged: a residual sub-layer can always choose to do nothing. Information in x is never lost unless the update cancels it, and during training
            the gradient of y with respect to x always includes the identity.
          </Insight>
        </Panel>
      )}
    </div>
  );
}

// ── 4. LayerNorm and RMSNorm ────────────────────────────────────────────────────

export function NormsExplorer({ state, dispatch }: { state: NormState; dispatch: Dispatch<NormAction> }) {
  const view = useMemo(() => normView(state), [state]);
  const features = columnLabels(state.x.length, "d");
  return (
    <div className="flex flex-col gap-6">
      <Panel title="1. One token row and the learned parameters" headingId="tb-norm-inputs" description="Normalisation works on ONE token's features. Type x (up to ±999), γ and β, and choose ε.">
        <PresetPicker presets={NORM_PRESETS} current={state.preset} onSelect={(id) => dispatch({ type: "preset", id })} />
        <div className="flex flex-wrap gap-6">
          <VectorEditor name="x" values={state.x} tone="a" onInput={(index, raw) => dispatch({ type: "edit", field: "x", index, raw })} />
          <VectorEditor name="γ" values={state.gamma} tone="b" onInput={(index, raw) => dispatch({ type: "edit", field: "gamma", index, raw })} />
          <VectorEditor name="β (LayerNorm only)" values={state.beta} tone="b" onInput={(index, raw) => dispatch({ type: "edit", field: "beta", index, raw })} />
        </div>
        <div className="flex flex-wrap gap-x-6 gap-y-3">
          <OptionGroup label="ε" options={EPSILONS.map((e) => ({ value: e, label: String(e) }))} value={state.epsilon} onChange={(epsilon) => dispatch({ type: "epsilon", epsilon })} />
          <OptionGroup label="Features d" options={[2, 3, 4, 6, 8].map((v) => ({ value: v, label: String(v) }))} value={state.x.length} onChange={(width) => dispatch({ type: "width", width })} />
        </div>
        <ResetButton onReset={() => dispatch({ type: "reset" })} />
      </Panel>
      {!view.ok ? (
        <ComputeError message={view.message} />
      ) : (
        <>
          <Panel title="2. LayerNorm, step by step" headingId="tb-norm-layer" description="Centre with μ, divide by √(σ² + ε), then scale by γ and shift by β.">
            <StatList
              label="LayerNorm statistics"
              stats={[
                { label: "μ (mean)", value: number(view.value.layer.means[0] ?? 0, 4) },
                { label: "σ² (variance)", value: number(view.value.layer.variances[0] ?? 0, 4) },
                { label: "√(σ² + ε)", value: number(view.value.layer.scales[0] ?? 0, 4) },
                { label: "ε", value: String(state.epsilon) },
              ]}
            />
            <VectorRow
              features={features}
              vectors={[
                { name: "x", values: state.x, tone: "input" },
                { name: "x − μ", values: view.value.centred, tone: "norm" },
                { name: "÷ √(σ² + ε)", values: view.value.standardised, tone: "norm" },
                { name: "· γ + β", values: view.value.layer.output[0] ?? [], tone: "output" },
              ]}
              operators={["→", "→", "→"]}
            />
          </Panel>
          <Panel title="3. RMSNorm" headingId="tb-norm-rms" description="No centring and no β: divide by √(mean(x²) + ε), then scale by γ.">
            <StatList label="RMSNorm statistics" stats={[{ label: "mean(x²)", value: number(view.value.rms.variances[0] ?? 0, 4) }, { label: "RMS", value: number(view.value.rms.scales[0] ?? 0, 4) }]} />
            <VectorRow features={features} vectors={[{ name: "x", values: state.x, tone: "input" }, { name: "RMSNorm(x)", values: view.value.rms.output[0] ?? [], tone: "norm" }, { name: "LayerNorm(x)", values: view.value.layer.output[0] ?? [], tone: "output" }]} operators={["→", "vs"]} />
            <Insight title="Try the presets">
              “Shifted by 100” gives LayerNorm the same output as [1, 2, 3, 4], because it removes the mean; RMSNorm&rsquo;s output changes. “Constant row” has σ² = 0: only ε keeps the division finite,
              and a larger ε shrinks small variations more.
            </Insight>
          </Panel>
        </>
      )}
    </div>
  );
}

// ── Shared block settings ───────────────────────────────────────────────────────

function BlockSettingsPanel<S extends BlockSettings>({ state, dispatch, headingId, children }: { state: S; dispatch: (action: BlockSettingsAction) => void; headingId: string; children?: ReactNode }) {
  const tokens = tokenLabels(state.n);
  return (
    <Panel title="1. Inputs and layers" headingId={headingId} aside={<Badge>{state.weights === "lesson" ? "Hand-made weights" : "Synthetic weights"}</Badge>} description="d_model = 4, two heads of width 2, d_ff = 8 (SwiGLU: 4 with lesson weights). Dropout is off: this is the inference path.">
        <div className="flex flex-wrap gap-x-6 gap-y-3">
          <OptionGroup label="Tokens n" options={[1, 2, 3, 4].map((v) => ({ value: v, label: String(v) }))} value={state.n} onChange={(n) => dispatch({ type: "length", n })} />
          <OptionGroup label="Normalisation" options={[{ value: "layer", label: "LayerNorm" }, { value: "rms", label: "RMSNorm" }]} value={state.norm} onChange={(norm) => dispatch({ type: "norm", norm })} />
          <OptionGroup label="FFN" options={[{ value: "standard", label: "Standard" }, { value: "swiglu", label: "SwiGLU" }]} value={state.ffn} onChange={(ffn) => dispatch({ type: "ffn", ffn })} />
          {state.ffn === "standard" && <OptionGroup label="Activation" options={ACTIVATION_OPTIONS} value={state.activation} onChange={(activation) => dispatch({ type: "activation", activation })} />}
          <OptionGroup label="Weights" options={WEIGHT_SETS.map((w) => ({ value: w.value, label: w.label }))} value={state.weights} onChange={(weights) => dispatch({ type: "weights", weights })} />
          <OptionGroup label="Causal mask" options={[{ value: "off", label: "Off" }, { value: "on", label: "On" }]} value={state.causal ? "on" : "off"} onChange={(v) => dispatch({ type: "causal", causal: v === "on" })} />
        </div>
        {children}
        <details className="rounded-xl border border-line bg-canvas/40 px-4 py-3">
          <summary className="cursor-pointer rounded text-sm text-blue-300 focus-visible:outline-2 focus-visible:outline-accent">Edit the input x</summary>
          <div className="mt-3">
            <MatrixEditor name="x" rowLabels={tokens} columnLabels={D4} values={state.x.slice(0, state.n)} onInput={(row, column, raw) => dispatch({ type: "edit", row, column, raw })} />
          </div>
        </details>
      </Panel>
  );
}

// ── 5. Pre-LN versus Post-LN ────────────────────────────────────────────────────

export function PrePostExplorer({ state, dispatch }: { state: CompareState; dispatch: Dispatch<CompareAction> }) {
  const view = useMemo(() => compareView(state), [state]);
  const tokens = tokenLabels(state.n);
  const columns = (label: string, block: TransformerBlockResult) => (
    <div className="flex min-w-0 flex-col gap-2 rounded-xl border border-line bg-canvas/40 p-3">
      <p className="text-sm font-medium text-fg">{label}</p>
      <Scroll label={`${label} stages`}>
        <div className="flex w-max items-start gap-3">
          {(block.arrangement === "pre"
            ? [
                { name: "Norm₁(x)", values: block.norm1?.output ?? [], tone: TONES.norm.text },
                { name: "h = x + MHA", values: block.hidden, tone: TONES.residual.text },
                { name: "Norm₂(h)", values: block.norm2?.output ?? [], tone: TONES.norm.text },
                { name: "y = h + FFN", values: block.output, tone: TONES.output.text },
              ]
            : [
                { name: "x + MHA(x)", values: block.residual1, tone: TONES.residual.text },
                { name: "h = Norm₁(·)", values: block.hidden, tone: TONES.norm.text },
                { name: "h + FFN(h)", values: block.residual2, tone: TONES.residual.text },
                { name: "y = Norm₂(·)", values: block.output, tone: TONES.output.text },
              ]
          ).map((t) => (
            <GroupedTensor key={t.name} tensor={tensor(t.name, t.values, tokens, D4)} nameClass={t.tone} highlightRow={state.token} />
          ))}
        </div>
      </Scroll>
    </div>
  );
  return (
    <div className="flex flex-col gap-6">
      <BlockSettingsPanel state={state} dispatch={dispatch} headingId="tb-pp-config">
        <ResetButton onReset={() => dispatch({ type: "reset" })} />
      </BlockSettingsPanel>
      {!view.ok ? (
        <ComputeError message={view.message} />
      ) : (
        <Panel title="2. The same weights in both arrangements" headingId="tb-pp-compare" description="Pre-LN: h = x + MHA(Norm₁(x)), y = h + FFN(Norm₂(h)). Post-LN: h = Norm₁(x + MHA(x)), y = Norm₂(h + FFN(h)).">
          {columns("Pre-LN", view.value.pre)}
          {columns("Post-LN", view.value.post)}
          <ToggleGroup label="Token" options={tokens.map((t, i) => ({ label: t, value: i }))} value={state.token} onChange={(token) => dispatch({ type: "token", token })} />
          <VectorRow
            features={D4}
            vectors={[
              { name: `x (${tokens[state.token]})`, values: state.x[state.token] ?? [], tone: "input" },
              { name: "y Pre-LN", values: view.value.pre.output[state.token] ?? [], tone: "output" },
              { name: "y Post-LN", values: view.value.post.output[state.token] ?? [], tone: "norm" },
            ]}
          />
          <StatList label="Difference" stats={[{ label: "largest |Pre − Post|", value: number(Math.max(...view.value.difference.flat()), 3) }]} />
          <Insight title="What to notice">
            Post-LN outputs always have mean 0 (LayerNorm) or RMS 1 (RMSNorm) per token; Pre-LN outputs keep the scale of x plus the updates. Same ingredients, different numbers.
          </Insight>
        </Panel>
      )}
    </div>
  );
}

// ── 6. Complete block stack ─────────────────────────────────────────────────────

export function StackExplorer({ state, dispatch }: { state: StackState; dispatch: Dispatch<StackAction> }) {
  const view = useMemo(() => stackView(state), [state]);
  const tokens = tokenLabels(state.n);
  const block = view.ok ? view.value.stack.blocks[state.inspectBlock] : undefined;
  const stageLabels: Record<(typeof BLOCK_STAGES)[number], string> = { input: "x", norm1: "Norm₁", attention: "MHA", residual1: "+ residual", norm2: "Norm₂", ffn: "FFN", residual2: "+ residual", output: "y" };
  return (
    <div className="flex flex-col gap-6">
      <BlockSettingsPanel state={state} dispatch={dispatch} headingId="tb-stack-config">
        <div className="flex flex-wrap gap-x-6 gap-y-3">
          <OptionGroup label="Blocks" options={Array.from({ length: MAX_LAB_BLOCKS }, (_, i) => ({ value: i + 1, label: String(i + 1) }))} value={state.blocks} onChange={(blocks) => dispatch({ type: "blocks", blocks })} />
          <OptionGroup label="Arrangement" options={[{ value: "pre", label: "Pre-LN" }, { value: "post", label: "Post-LN" }]} value={state.arrangement} onChange={(arrangement) => dispatch({ type: "arrangement", arrangement })} />
          <OptionGroup label="Final norm" options={[{ value: "on", label: "On" }, { value: "off", label: "Off" }]} value={state.finalNorm ? "on" : "off"} onChange={(v) => dispatch({ type: "finalNorm", finalNorm: v === "on" })} />
        </div>
        <ResetButton onReset={() => dispatch({ type: "reset" })} />
      </BlockSettingsPanel>
      {!view.ok || !block ? (
        <ComputeError message={view.ok ? "No block to inspect." : view.message} />
      ) : (
        <>
          <Panel title="2. The residual stream through the stack" headingId="tb-stack-stream" description="Each block's output, as a small heat grid; the last one goes through the final norm if it is on.">
            <Scroll label="Stream after each block">
              <ol className="flex w-max items-end gap-3">
                <li>
                  <MiniMatrix name="x" values={state.x.slice(0, state.n)} hex={TONES.input.hex} cell={12} />
                </li>
                {view.value.stack.blocks.map((b, i) => (
                  <li key={i} className={`rounded-md p-1 ${i === state.inspectBlock ? "ring-2 ring-accent" : ""}`}>
                    <MiniMatrix name={`block ${i + 1}`} values={b.output} hex={TONES.residual.hex} cell={12} />
                  </li>
                ))}
                {view.value.stack.finalNorm && (
                  <li>
                    <MiniMatrix name="final norm" values={view.value.stack.output} hex={TONES.norm.hex} cell={12} />
                  </li>
                )}
              </ol>
            </Scroll>
            <StatList
              label="Cost"
              stats={[
                { label: "Parameters", value: view.value.parameters.toLocaleString("en-US"), hint: "no biases in this lab" },
                { label: "Multiplications", value: view.value.multiplications.toLocaleString("en-US"), hint: `${Math.round(view.value.ffnShare * 100)}% in the FFN` },
              ]}
            />
          </Panel>
          <Panel title="3. Inspect one stage" headingId="tb-stack-inspect" description="Choose a block and a stage; the configuration above is kept.">
            <ToggleGroup label="Block" options={view.value.stack.blocks.map((_, i) => ({ label: String(i + 1), value: i }))} value={state.inspectBlock} onChange={(b) => dispatch({ type: "inspect", block: b })} />
            <StageRail label="Stages of one block" stages={BLOCK_STAGES.map((s) => ({ id: s, label: stageLabels[s] }))} current={state.stage} onSelect={(stage) => dispatch({ type: "stage", stage })} />
            <Scroll label="Stage tensors">
              <div className="flex w-max items-start gap-4">
                {stageTensors(block, state.stage).map((t) => (
                  <GroupedTensor key={t.name} tensor={tensor(t.name, t.values, tokens, t.name.startsWith("A_") ? tokens : columnLabels(t.values[0]?.length ?? 0, t.values[0]?.length === 4 ? "d" : "h"))} />
                ))}
              </div>
            </Scroll>
            {state.stage === "attention" && (
              <div className="grid gap-3 md:grid-cols-2">
                {block.attention.heads.map((h) => (
                  <div key={h.head} className="flex min-w-0 flex-col gap-1">
                    <p className="text-xs" style={{ color: headStyle(h.head).hex }}>
                      Head {h.head + 1}: where {tokens[tokens.length - 1]} looks
                    </p>
                    <TokenArcs tokens={tokens} weights={h.weights[tokens.length - 1] ?? []} allowed={h.allowed[tokens.length - 1] ?? []} query={tokens.length - 1} hex={headStyle(h.head).hex} label={`Head ${h.head + 1}`} />
                  </div>
                ))}
              </div>
            )}
          </Panel>
        </>
      )}
    </div>
  );
}
