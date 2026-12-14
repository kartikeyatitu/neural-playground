import { useCallback, useEffect, useMemo, useState, useSyncExternalStore, type Dispatch } from "react";
import { Badge, Panel } from "@/components/experiments/tokenization/Panel";
import { BUTTON, Insight, StatList, pillClass } from "@/components/experiments/tokenization/lab-ui";
import { CameraControls } from "@/components/visualization/CameraControls";
import { SceneSvg } from "@/components/visualization/SceneSvg";
import { useOrbitControls } from "@/components/visualization/useOrbitControls";
import { formatCompact } from "@/lib/embeddings/similarity";
import { distance } from "@/lib/embeddings/vector-math";
import type { CameraState } from "@/lib/visualization/camera";
import { project4to3, type Projection4 } from "@/lib/visualization/projection";
import { buildScene, projectWorldPoints, type SceneInput } from "@/lib/visualization/scene";
import { tesseract } from "@/lib/visualization/shapes";
import { apply, compose, degreesToRadians } from "@/lib/visualization/transforms";
import { PLANES_4D, type Plane4 } from "@/lib/visualization/types";
import { tesseractSceneObjects } from "@/lib/visualization/vector-scene";
import type { SpaceView, TesseractAction, TesseractState } from "./vector-space-state";

/** Distance from the 3D "screen" to the 4D viewer. Vertices have length 2, so |w| ≤ 2 < D − 0.5. */
const VIEWER_DISTANCE = 3;
const DEGREES_PER_SECOND = 30;
const { vertices: VERTICES, edges: EDGES } = tesseract(1);
const VIEWS: readonly { id: SpaceView; label: string }[] = [
  { id: "camera", label: "3D view" },
  { id: "xy", label: "XY" },
  { id: "xz", label: "XZ" },
  { id: "yz", label: "YZ" },
];

const reducedMotionQuery = "(prefers-reduced-motion: reduce)";
const subscribeMotion = (onChange: () => void) => {
  const query = window.matchMedia(reducedMotionQuery);
  query.addEventListener("change", onChange);
  return () => query.removeEventListener("change", onChange);
};
const fmt = (v: readonly number[]) => `[${v.map((x) => formatCompact(x)).join(", ")}]`;

/** E6: a tesseract (4D hypercube) generated, rotated in 4D and projected, drawn as SVG. */
export function TesseractExplorer({ state, dispatch }: { state: TesseractState; dispatch: Dispatch<TesseractAction> }) {
  const onCamera = useCallback((update: (camera: CameraState) => CameraState) => dispatch({ type: "camera", update }), [dispatch]);
  const interaction = useOrbitControls(onCamera);
  const reducedMotion = useSyncExternalStore(subscribeMotion, () => window.matchMedia(reducedMotionQuery).matches, () => false);
  const [vertex, setVertex] = useState(15);

  // Animation: advance the chosen plane's angle each frame while playing.
  useEffect(() => {
    if (!state.playing) return;
    let frame = 0;
    let last = performance.now();
    const tick = (now: number) => {
      dispatch({ type: "advance", degrees: ((now - last) / 1000) * DEGREES_PER_SECOND });
      last = now;
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [state.playing, dispatch]);

  const rotations = useMemo(
    () => PLANES_4D.filter((plane) => state.rotation[plane] !== 0).map((plane) => ({ plane, angle: degreesToRadians(state.rotation[plane]) })),
    [state.rotation],
  );
  const projection4: Projection4 = state.projection === "perspective" ? { kind: "perspective", viewerDistance: VIEWER_DISTANCE, minDenominator: 0.5 } : { kind: "orthographic" };
  const pipeline: Omit<SceneInput, "objects" | "hidden"> = {
    dimension: 4,
    view: state.view === "camera" ? { kind: "camera", camera: state.camera } : { kind: "plane", plane: state.view },
    rotation4: rotations,
    projection4,
  };
  const { objects, groups } = useMemo(() => tesseractSceneObjects(1), []);
  const scene = buildScene({ ...pipeline, objects });

  // Lengths: all 32 edges are 2 in 4D after any rotation; on screen they vary.
  const matrix = compose(4, rotations);
  const rotatedVertices = VERTICES.map((v) => apply(matrix, v));
  const trueLengths = EDGES.map(([i, j]) => distance(rotatedVertices[i] ?? [], rotatedVertices[j] ?? []));
  const screen = projectWorldPoints(pipeline, VERTICES);
  const screenLengths = EDGES.map(([i, j]) => {
    const a = screen[i];
    const b = screen[j];
    return a && b ? Math.hypot(a.x - b.x, a.y - b.y) : Number.NaN;
  }).filter(Number.isFinite);

  const chosen = VERTICES[vertex] ?? [];
  const chosenRotated = rotatedVertices[vertex] ?? [];
  const chosen3 = project4to3(chosenRotated, projection4);
  const chosenScreen = screen[vertex];

  const description = `A tesseract: 16 vertices and 32 edges, rotated ${rotations.length === 0 ? "not at all" : rotations.map((r) => `${state.rotation[r.plane]}° in ${r.plane.toUpperCase()}`).join(", ")}, projected ${state.projection === "perspective" ? "in perspective" : "orthographically"} from 4D to 3D and then onto the screen.`;

  return (
    <div className="grid gap-6 xl:grid-cols-[minmax(0,1.1fr)_minmax(0,1fr)] xl:items-start">
      <div className="flex min-w-0 flex-col gap-6">
        <Panel title="Projected tesseract" headingId="tesseract-drawing-heading" aside={<Badge>4D → 3D → screen</Badge>} description="Generated from its 16 corners, rotated in 4D, then projected twice. Not an image: every line is recalculated as you change it.">
          <div role="group" aria-label="View" className="flex flex-wrap gap-2">
            {VIEWS.map((view) => (
              <button key={view.id} type="button" aria-pressed={state.view === view.id} onClick={() => dispatch({ type: "setView", view: view.id })} className={pillClass(state.view === view.id)}>
                {view.label}
              </button>
            ))}
          </div>
          <SceneSvg scene={scene} description={description} {...(state.view === "camera" ? { interaction } : {})} viewport={{ size: 400, extent: 3.6, padding: 12 }} className="mx-auto max-w-xl" />
          {state.view === "camera" && <CameraControls onCamera={onCamera} />}
          <ul className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted" aria-label="Edge colours">
            <li><span aria-hidden="true" className="mr-1.5 inline-block size-2.5 rounded-full bg-blue-400" />cube at w = +1 ({groups["w-positive"]} edges)</li>
            <li><span aria-hidden="true" className="mr-1.5 inline-block size-2.5 rounded-full bg-amber-300" />cube at w = −1 ({groups["w-negative"]} edges)</li>
            <li><span aria-hidden="true" className="mr-1.5 inline-block size-2.5 rounded-full bg-emerald-300" />edges along w joining them ({groups["w-connecting"]})</li>
          </ul>
        </Panel>

        <Panel title="Rotate and project" headingId="tesseract-controls-heading" description="Rotations in XW, YW and ZW are the ones with no 3D equivalent.">
          <div className="flex flex-wrap items-center gap-2">
            <button type="button" onClick={() => dispatch({ type: state.playing ? "pause" : "play" })} className={BUTTON.primary}>
              {state.playing ? "Pause" : "Play"}
            </button>
            <label className="flex items-center gap-2 text-sm text-fg">
              Animate
              <select
                value={state.animatePlane}
                onChange={(event) => dispatch({ type: "setAnimatePlane", plane: event.target.value as Plane4 })}
                className="rounded-lg border border-line bg-canvas px-2 py-1.5 font-mono text-sm text-fg focus-visible:outline-2 focus-visible:outline-accent"
              >
                {PLANES_4D.map((plane) => (
                  <option key={plane} value={plane}>
                    {plane.toUpperCase()}
                  </option>
                ))}
              </select>
            </label>
            <button type="button" onClick={() => dispatch({ type: "resetRotation" })} className={BUTTON.ghost}>
              Reset rotation
            </button>
          </div>
          {reducedMotion && (
            <p className="text-xs text-muted">Your system asks for reduced motion, so nothing moves unless you press Play; the sliders work without animation.</p>
          )}
          <div className="flex flex-col gap-3">
            {PLANES_4D.map((plane) => (
              <label key={plane} className="grid grid-cols-[3rem_minmax(0,1fr)_3.5rem] items-center gap-3 text-sm">
                <span className="font-mono text-fg">{plane.toUpperCase()}</span>
                <input
                  type="range"
                  min={-180}
                  max={180}
                  step={1}
                  value={Math.round(state.rotation[plane])}
                  onChange={(event) => dispatch({ type: "setRotation", plane, degrees: Number(event.target.value) })}
                  aria-label={`Rotation in the ${plane.toUpperCase()} plane`}
                  className="w-full accent-blue-500"
                />
                <output className="text-right font-mono text-blue-300">{Math.round(state.rotation[plane])}°</output>
              </label>
            ))}
          </div>
          <fieldset className="flex flex-wrap gap-x-5 gap-y-2 text-sm text-fg">
            <legend className="mb-1 text-sm font-medium text-fg">4D → 3D projection</legend>
            {(["perspective", "orthographic"] as const).map((mode) => (
              <label key={mode} className="flex items-center gap-2">
                <input type="radio" name="tesseract-projection" checked={state.projection === mode} onChange={() => dispatch({ type: "setProjection", projection: mode })} className="size-4 accent-blue-500" />
                {mode === "perspective" ? `Perspective, D = ${VIEWER_DISTANCE}` : "Orthographic (drop w)"}
              </label>
            ))}
          </fieldset>
        </Panel>
      </div>

      <div className="flex min-w-0 flex-col gap-6">
        <Panel title="What you are looking at" headingId="tesseract-facts-heading" aside={<Badge>Computed</Badge>}>
          <StatList
            label="Tesseract structure"
            stats={[
              { label: "Vertices", value: VERTICES.length, hint: "every (±1, ±1, ±1, ±1)" },
              { label: "Edges", value: EDGES.length, hint: "4 meet at each vertex" },
              { label: "Edge length in 4D", value: formatCompact(Math.max(...trueLengths)), hint: `all ${trueLengths.filter((l) => Math.abs(l - 2) < 1e-9).length} edges` },
              {
                label: "Edge length drawn",
                value: screenLengths.length ? `${formatCompact(Math.min(...screenLengths))}–${formatCompact(Math.max(...screenLengths))}` : "—",
                hint: "varies with the view",
              },
            ]}
          />
          <p className="text-sm leading-6 text-muted">
            In 4D every edge has length 2, after any rotation. On screen the same edges have different lengths: the drawing is a projection,
            and projections do not preserve lengths or angles.
          </p>
        </Panel>

        <Panel title="Follow one vertex" headingId="tesseract-vertex-heading" description="The same corner at each stage of the pipeline.">
          <label className="flex items-center gap-2 text-sm text-fg">
            Vertex
            <select
              value={vertex}
              onChange={(event) => setVertex(Number(event.target.value))}
              className="rounded-lg border border-line bg-canvas px-2 py-1.5 font-mono text-sm text-fg focus-visible:outline-2 focus-visible:outline-accent"
            >
              {VERTICES.map((v, i) => (
                <option key={i} value={i}>
                  {i}: {fmt(v)}
                </option>
              ))}
            </select>
          </label>
          <dl className="grid gap-x-4 gap-y-1.5 font-mono text-sm sm:grid-cols-[9rem_minmax(0,1fr)]">
            <dt className="font-sans text-xs text-muted">1. Original (4D)</dt>
            <dd className="text-fg">{fmt(chosen)}</dd>
            <dt className="font-sans text-xs text-muted">2. Rotated (4D)</dt>
            <dd className="text-fg">{fmt(chosenRotated)}</dd>
            <dt className="font-sans text-xs text-muted">3. Projected (3D)</dt>
            <dd className="text-fg">{chosen3.ok ? fmt([chosen3.point.x, chosen3.point.y, chosen3.point.z]) : "cannot be projected"}</dd>
            <dt className="font-sans text-xs text-muted">4. On screen (2D)</dt>
            <dd className="text-blue-300">{chosenScreen ? fmt([chosenScreen.x, chosenScreen.y]) : "—"}</dd>
          </dl>
          {state.projection === "perspective" && chosen3.ok && (
            <p className="text-xs leading-5 text-muted">
              Step 3 scales x, y, z by D / (D − w) = {VIEWER_DISTANCE} / ({VIEWER_DISTANCE} − {formatCompact(chosenRotated[3] ?? 0)}) ≈{" "}
              {formatCompact(VIEWER_DISTANCE / (VIEWER_DISTANCE - (chosenRotated[3] ?? 0)))}.
            </p>
          )}
        </Panel>

        <Insight title="Why it looks like a cube inside a cube">
          A tesseract is two cubes, one at w = −1 and one at w = +1, with every corner joined to its partner along w. In a perspective
          projection the cube with larger w is nearer the 4D viewer and drawn larger, so you see a small cube inside a large one,
          joined at the corners. With orthographic projection and no rotation, w is simply dropped and the two cubes land exactly on top of
          each other. Rotate in XW, YW or ZW and the cubes pass through each other: that is a rigid 4D rotation seen through its shadow.
        </Insight>
      </div>
    </div>
  );
}
