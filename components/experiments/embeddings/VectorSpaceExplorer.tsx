import { useCallback, useMemo, type Dispatch } from "react";
import { Badge, Panel } from "@/components/experiments/tokenization/Panel";
import { BUTTON, Insight, pillClass } from "@/components/experiments/tokenization/lab-ui";
import { CameraControls } from "@/components/visualization/CameraControls";
import { SceneSvg } from "@/components/visualization/SceneSvg";
import { useOrbitControls } from "@/components/visualization/useOrbitControls";
import { analyseVectors, formatCompact } from "@/lib/embeddings/similarity";
import { formatNumber } from "@/lib/embeddings/vector-math";
import type { CameraState } from "@/lib/visualization/camera";
import { minimumViewerDistance, pictureAngleDegrees, type Projection4 } from "@/lib/visualization/projection";
import { buildScene, projectWorldPoints, type SceneInput, type SceneTone } from "@/lib/visualization/scene";
import { apply, compose, degreesToRadians } from "@/lib/visualization/transforms";
import { PLANES_4D } from "@/lib/visualization/types";
import { vectorSceneObjects } from "@/lib/visualization/vector-scene";
import { CosineSteps, DotProductSteps, MagnitudeSteps } from "./similarity/CalculationSteps";
import { NumberField } from "@/components/experiments/shared/NumberField";
import {
  MAX_VECTORS,
  MIN_VECTORS,
  SPACE_LIMIT,
  presetsFor,
  type SpaceView,
  type VectorSpaceAction,
  type VectorSpaceState,
} from "./vector-space-state";

const AXES = ["x", "y", "z", "w"] as const;
const TONE_BY_LABEL: Record<string, SceneTone> = { A: "primary", B: "secondary", C: "accent", D: "muted" };
const SWATCH: Record<SceneTone, string> = {
  primary: "bg-blue-400",
  secondary: "bg-amber-300",
  accent: "bg-emerald-300",
  muted: "bg-violet-300",
  axis: "bg-muted",
  grid: "bg-line",
};
const VIEWS: readonly { id: SpaceView; label: string }[] = [
  { id: "camera", label: "3D view" },
  { id: "xy", label: "XY" },
  { id: "xz", label: "XZ" },
  { id: "yz", label: "YZ" },
];
const PLANE_NOTES: Record<string, string> = {
  xy: "turns x towards y",
  xz: "turns x towards z",
  yz: "turns y towards z",
  xw: "mixes x with the hidden w",
  yw: "mixes y with the hidden w",
  zw: "mixes z with the hidden w",
};

const fmtVector = (v: readonly number[]) => `[${v.map((x) => formatCompact(x)).join(", ")}]`;

/**
 * The 3D and 4D vector explorers. Every number comes from lib/embeddings (true values, on
 * the original vectors) or lib/visualization (the picture); this component only wires them up.
 */
export function VectorSpaceExplorer({ state, dispatch }: { state: VectorSpaceState; dispatch: Dispatch<VectorSpaceAction> }) {
  const { dimension } = state;
  const is4D = dimension === 4;
  const onCamera = useCallback((update: (camera: CameraState) => CameraState) => dispatch({ type: "camera", update }), [dispatch]);
  const interaction = useOrbitControls(onCamera);

  const rotations = useMemo(
    () => (is4D ? PLANES_4D.filter((plane) => state.rotation[plane] !== 0).map((plane) => ({ plane, angle: degreesToRadians(state.rotation[plane]) })) : []),
    [is4D, state.rotation],
  );
  const projection4: Projection4 =
    state.projection === "orthographic" ? { kind: "orthographic" } : { kind: "perspective", viewerDistance: minimumViewerDistance(SPACE_LIMIT, 2), minDenominator: 2 };

  const sceneVectors = state.vectors.map((v) => ({ ...v, tone: TONE_BY_LABEL[v.label] ?? "muted" }));
  const first = state.vectors.find((v) => v.id === state.compare[0]);
  const second = state.vectors.find((v) => v.id === state.compare[1]);

  const pipeline: Omit<SceneInput, "objects" | "hidden"> = {
    dimension,
    view: state.view === "camera" ? { kind: "camera", camera: state.camera } : { kind: "plane", plane: state.view },
    ...(is4D ? { rotation4: rotations, projection4 } : {}),
  };
  const scene = buildScene({
    ...pipeline,
    objects: vectorSceneObjects({ dimension, vectors: sceneVectors, compare: state.compare, axisLength: SPACE_LIMIT, grid: state.grid, projectionLine: state.projectionLine }),
  });

  // True values: always from the original vectors, never from the picture.
  const truth = first && second ? analyseVectors(first.coords, second.coords) : null;
  const trueAngle = truth?.ok && truth.cosine.defined ? truth.cosine.degrees : null;
  // What the picture shows: the same pipeline as the drawing, measured on screen.
  const [origin, tipA, tipB] = first && second ? projectWorldPoints(pipeline, [new Array<number>(dimension).fill(0), first.coords, second.coords]) : [];
  const pictureAngle = origin && tipA && tipB ? pictureAngleDegrees(tipA, tipB, origin) : null;
  const gap = trueAngle !== null && pictureAngle !== null ? Math.abs(trueAngle - pictureAngle) : null;

  const rotationMatrix = is4D && rotations.length > 0 ? compose(4, rotations) : null;
  const rotated = rotationMatrix && first && second ? [apply(rotationMatrix, first.coords), apply(rotationMatrix, second.coords)] : null;
  const rotatedTruth = rotated ? analyseVectors(rotated[0] ?? [], rotated[1] ?? []) : null;
  const names: [string, string] = [first?.label ?? "A", second?.label ?? "B"];
  const preset = presetsFor(dimension).find((p) => p.id === state.preset);

  const description = [
    `${dimension}D vectors ${state.vectors.map((v) => `${v.label} ${fmtVector(v.coords)}`).join(", ")}, shown ${state.view === "camera" ? "in a rotatable 3D view" : `in the ${state.view.toUpperCase()} plane`}.`,
    trueAngle !== null ? `True angle between ${names[0]} and ${names[1]}: ${formatNumber(trueAngle, 1)} degrees.` : "",
    pictureAngle !== null ? `Angle in the picture: ${formatNumber(pictureAngle, 1)} degrees.` : "",
  ]
    .filter(Boolean)
    .join(" ");

  return (
    <div className="grid gap-6 xl:grid-cols-[minmax(0,1.1fr)_minmax(0,1fr)] xl:items-start">
      <div className="flex min-w-0 flex-col gap-6">
        <Panel
          title="Drawing"
          headingId={`space${dimension}-drawing-heading`}
          aside={<Badge>{is4D ? "4D → 3D → screen" : "3D → screen"}</Badge>}
          description={
            is4D
              ? "Four coordinates cannot be drawn directly: the vectors are rotated in 4D, projected to 3D, then onto your screen."
              : "A 3D scene projected onto your screen. Rotate it to see the vectors from any side."
          }
        >
          <div role="group" aria-label="View" className="flex flex-wrap gap-2">
            {VIEWS.map((view) => (
              <button key={view.id} type="button" aria-pressed={state.view === view.id} onClick={() => dispatch({ type: "setView", view: view.id })} className={pillClass(state.view === view.id)}>
                {view.label}
              </button>
            ))}
          </div>
          <SceneSvg scene={scene} description={description} {...(state.view === "camera" ? { interaction } : {})} className="mx-auto max-w-xl" />
          {state.view === "camera" ? (
            <CameraControls onCamera={onCamera} />
          ) : (
            <p className="text-xs text-muted">
              Looking straight down the {AXES.find((axis) => !state.view.includes(axis) && axis !== "w")} axis: only the {state.view.toUpperCase()} coordinates are
              drawn. Choose 3D view to rotate.
            </p>
          )}
          <div className="flex flex-wrap gap-x-5 gap-y-2 text-sm text-fg">
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={state.grid} onChange={() => dispatch({ type: "toggleGrid" })} className="size-4 accent-blue-500" />
              Floor grid (XZ plane)
            </label>
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={state.projectionLine} onChange={() => dispatch({ type: "toggleProjectionLine" })} className="size-4 accent-blue-500" />
              Projection of {names[0]} onto {names[1]}
            </label>
          </div>
        </Panel>

        {is4D && (
          <Panel title="4D rotation and projection" headingId="space4-rotation-heading" description="Rotations preserve every length and angle; only the picture changes.">
            <fieldset className="flex flex-col gap-2">
              <legend className="mb-1 text-sm font-medium text-fg">4D → 3D projection</legend>
              {(["orthographic", "perspective"] as const).map((mode) => (
                <label key={mode} className="flex items-start gap-2 text-sm text-fg">
                  <input type="radio" name="projection4" checked={state.projection === mode} onChange={() => dispatch({ type: "setProjection", projection: mode })} className="mt-1 size-4 accent-blue-500" />
                  <span>
                    {mode === "orthographic" ? "Orthographic: drop w" : `Perspective: (x, y, z) · D / (D − w), D = ${minimumViewerDistance(SPACE_LIMIT, 2)}`}
                    <span className="block text-xs text-muted">
                      {mode === "orthographic" ? "Like a shadow: points that differ only in w land on the same spot." : "Points with larger w are nearer the 4D viewer and drawn larger."}
                    </span>
                  </span>
                </label>
              ))}
            </fieldset>
            <details className="rounded-xl border border-line bg-canvas/40 px-4 py-3">
              <summary className="cursor-pointer rounded text-sm font-medium text-blue-300 focus-visible:outline-2 focus-visible:outline-accent">
                Rotate in the six planes of 4D space
              </summary>
              <div className="mt-3 flex flex-col gap-3">
                {PLANES_4D.map((plane) => (
                  <label key={plane} className="grid grid-cols-[3rem_minmax(0,1fr)_3.5rem] items-center gap-3 text-sm">
                    <span className="font-mono text-fg">{plane.toUpperCase()}</span>
                    <input
                      type="range"
                      min={-180}
                      max={180}
                      step={1}
                      value={state.rotation[plane]}
                      onChange={(event) => dispatch({ type: "setRotation", plane, degrees: Number(event.target.value) })}
                      aria-label={`Rotation in the ${plane.toUpperCase()} plane, which ${PLANE_NOTES[plane]}`}
                      className="w-full accent-blue-500"
                    />
                    <output className="text-right font-mono text-blue-300">{state.rotation[plane]}°</output>
                  </label>
                ))}
                <p className="text-xs leading-5 text-muted">
                  XY, XZ and YZ turn ordinary 3D directions. XW, YW and ZW mix in the fourth axis, so in the picture vectors seem to
                  grow, shrink or pass through each other, even though no length or angle changes.
                </p>
                <button type="button" onClick={() => dispatch({ type: "resetRotation" })} className={`${BUTTON.secondary} self-start`}>
                  Reset rotation
                </button>
              </div>
            </details>
          </Panel>
        )}
      </div>

      <div className="flex min-w-0 flex-col gap-6">
        <Panel title="Vectors" headingId={`space${dimension}-vectors-heading`} aside={<Badge>±{SPACE_LIMIT}</Badge>} description={`Each vector has ${dimension} coordinates.`}>
          <ul className="flex flex-col gap-3">
            {state.vectors.map((vector) => (
              <li key={vector.id} className="flex flex-wrap items-end gap-2">
                <span className="flex w-8 items-center gap-1.5 pb-2 text-sm font-semibold text-fg">
                  <span aria-hidden="true" className={`size-2.5 rounded-full ${SWATCH[TONE_BY_LABEL[vector.label] ?? "muted"]}`} />
                  {vector.label}
                </span>
                {vector.coords.map((value, index) => (
                  <label key={index} className="flex flex-col gap-1 text-xs text-muted">
                    {AXES[index]}
                    <NumberField label={`${vector.label}, ${AXES[index]} coordinate`} value={value} onInput={(raw) => dispatch({ type: "setCoordinate", id: vector.id, index, raw })} />
                  </label>
                ))}
                {state.vectors.length > MIN_VECTORS && (
                  <button type="button" onClick={() => dispatch({ type: "removeVector", id: vector.id })} aria-label={`Remove vector ${vector.label}`} className={`${BUTTON.ghost} mb-0.5`}>
                    Remove
                  </button>
                )}
              </li>
            ))}
          </ul>
          <div className="flex flex-wrap items-center gap-2">
            {state.vectors.length < MAX_VECTORS && (
              <button type="button" onClick={() => dispatch({ type: "addVector" })} className={BUTTON.secondary}>
                Add a vector
              </button>
            )}
            <button type="button" onClick={() => dispatch({ type: "reset" })} className={BUTTON.ghost}>
              Reset
            </button>
          </div>
          <div role="group" aria-label="Example pairs" className="flex flex-wrap gap-2">
            {presetsFor(dimension).map((p) => (
              <button key={p.id} type="button" aria-pressed={state.preset === p.id} onClick={() => dispatch({ type: "loadPreset", id: p.id })} className={pillClass(state.preset === p.id)}>
                {p.label}
              </button>
            ))}
          </div>
          {preset && <p className="text-xs leading-5 text-muted">{preset.note}</p>}
        </Panel>

        <Panel title="Compare two vectors" headingId={`space${dimension}-compare-heading`} description="True values are calculated from all the coordinates, not from the drawing.">
          <div className="flex flex-wrap gap-4">
            {state.compare.map((id, slot) => (
              <label key={slot} className="flex flex-col gap-1 text-sm font-medium text-fg">
                {slot === 0 ? "First" : "Second"}
                <select
                  value={id}
                  onChange={(event) => dispatch({ type: "setCompare", slot: slot as 0 | 1, id: event.target.value })}
                  className="rounded-lg border border-line bg-canvas px-3 py-2 text-sm text-fg focus-visible:outline-2 focus-visible:outline-accent"
                >
                  {state.vectors.map((v) => (
                    <option key={v.id} value={v.id}>
                      {v.label}
                    </option>
                  ))}
                </select>
              </label>
            ))}
          </div>

          <dl className="grid grid-cols-2 gap-2">
            <div className="rounded-xl border border-line bg-canvas px-3 py-2">
              <dt className="text-xs text-muted">True angle ({dimension}D)</dt>
              <dd className="font-mono text-lg font-semibold text-fg">{trueAngle === null ? "undefined" : `${formatNumber(trueAngle, 1)}°`}</dd>
            </div>
            <div className="rounded-xl border border-line bg-canvas px-3 py-2">
              <dt className="text-xs text-muted">Angle in the picture</dt>
              <dd className="font-mono text-lg font-semibold text-fg">{pictureAngle === null ? "—" : `${formatNumber(pictureAngle, 1)}°`}</dd>
            </div>
          </dl>
          {gap !== null && gap > 1 && (
            <p role="status" className="text-xs leading-5 text-amber-200">
              The picture differs from the true angle by {formatNumber(gap, 1)}°. Projection onto a flat screen changes apparent angles; the true value is
              always calculated from the original coordinates.
            </p>
          )}
          {pictureAngle === null && trueAngle !== null && <p className="text-xs text-amber-200">In this view one vector collapses to a point, so the picture shows no angle at all.</p>}

          {truth?.ok && (
            <div className="flex flex-col gap-4">
              <DotProductSteps analysis={truth} names={names} />
              <MagnitudeSteps analysis={truth} names={names} />
              <CosineSteps analysis={truth} names={names} />
            </div>
          )}
        </Panel>

        {is4D && rotated && rotatedTruth?.ok && (
          <Panel title="Original and rotated" headingId="space4-rotated-heading" description="The 4D rotation changes the coordinates but not the geometry.">
            <div role="region" aria-label="Original and rotated coordinates" tabIndex={0} className="overflow-x-auto rounded-xl border border-line focus-visible:outline-2 focus-visible:outline-accent">
              <table className="w-full min-w-max text-left font-mono text-sm">
                <thead className="bg-canvas text-xs text-muted">
                  <tr>
                    <th scope="col" className="px-3 py-2 font-sans font-medium">Vector</th>
                    <th scope="col" className="px-3 py-2 font-sans font-medium">Original</th>
                    <th scope="col" className="px-3 py-2 font-sans font-medium">Rotated</th>
                    <th scope="col" className="px-3 py-2 font-sans font-medium">Length</th>
                  </tr>
                </thead>
                <tbody>
                  {[first, second].map((v, i) => (
                    <tr key={v?.id ?? i} className="border-t border-line">
                      <th scope="row" className="px-3 py-2 font-sans text-fg">{v?.label}</th>
                      <td className="px-3 py-2 text-muted">{fmtVector(v?.coords ?? [])}</td>
                      <td className="px-3 py-2 text-blue-300">{fmtVector(rotated[i] ?? [])}</td>
                      <td className="px-3 py-2 text-fg">{formatCompact(i === 0 ? rotatedTruth.magnitudeA.value : rotatedTruth.magnitudeB.value)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="text-sm leading-6 text-muted">
              Angle after rotation: <span className="font-mono text-fg">{rotatedTruth.cosine.defined ? `${formatNumber(rotatedTruth.cosine.degrees, 1)}°` : "undefined"}</span>, the same as before. A
              rotation is a rigid motion of the whole space.
            </p>
          </Panel>
        )}

        <Insight title={is4D ? "Seeing four dimensions" : "Depth and direction"}>
          {is4D
            ? "Every drawing of a 4D vector is a shadow. Different 4D vectors can cast the same shadow, which is why the true angle and the picture angle can disagree. Real embeddings have hundreds of dimensions, so the same caution applies even more strongly."
            : "A screen is flat, so a 3D picture always hides one direction. Rotate the view or pick a plane: the drawn angle changes, the true angle does not."}
        </Insight>
      </div>
    </div>
  );
}
