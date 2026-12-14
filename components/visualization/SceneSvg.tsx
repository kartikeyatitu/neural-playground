import type { PointerEventHandler, KeyboardEventHandler, Ref } from "react";
import { DEFAULT_VIEWPORT, arrowheadPoints, depthOpacity, depthRange, svgScale, toSvg, type Viewport } from "@/lib/visualization/render";
import type { Scene, SceneTone } from "@/lib/visualization/scene";

/** Tone → classes. The only place scene styling meets the design system. */
const STROKE: Record<SceneTone, string> = {
  axis: "stroke-muted",
  grid: "stroke-line",
  primary: "stroke-blue-400",
  secondary: "stroke-amber-300",
  accent: "stroke-emerald-300",
  muted: "stroke-violet-300",
};
const FILL: Record<SceneTone, string> = {
  axis: "fill-muted",
  grid: "fill-line",
  primary: "fill-blue-400",
  secondary: "fill-amber-300",
  accent: "fill-emerald-300",
  muted: "fill-violet-300",
};
const WIDTH: Record<SceneTone, number> = { axis: 1.25, grid: 1, primary: 2.25, secondary: 2.25, accent: 2, muted: 2 };

export interface SceneInteraction {
  ref?: Ref<SVGSVGElement>;
  onPointerDown?: PointerEventHandler<SVGSVGElement>;
  onPointerMove?: PointerEventHandler<SVGSVGElement>;
  onPointerUp?: PointerEventHandler<SVGSVGElement>;
  onPointerCancel?: PointerEventHandler<SVGSVGElement>;
  onKeyDown?: KeyboardEventHandler<SVGSVGElement>;
}

interface SceneSvgProps {
  scene: Scene;
  /** Accessible description of what is drawn; the numbers are also shown as text nearby. */
  description: string;
  viewport?: Viewport;
  /** Makes the drawing focusable and draggable (camera controls). */
  interaction?: SceneInteraction;
  className?: string;
}

/**
 * Draws a renderer-neutral Scene as SVG, in the scene's order (far to near, labels last), with
 * far geometry faded as a depth cue. All positions come from lib/visualization.
 */
export function SceneSvg({ scene, description, viewport = DEFAULT_VIEWPORT, interaction, className = "" }: SceneSvgProps) {
  const range = depthRange(scene);
  const interactive = Boolean(interaction?.onPointerDown);

  return (
    <svg
      ref={interaction?.ref}
      viewBox={`0 0 ${viewport.size} ${viewport.size}`}
      role="img"
      aria-label={description}
      tabIndex={interactive ? 0 : undefined}
      onPointerDown={interaction?.onPointerDown}
      onPointerMove={interaction?.onPointerMove}
      onPointerUp={interaction?.onPointerUp}
      onPointerCancel={interaction?.onPointerCancel}
      onKeyDown={interaction?.onKeyDown}
      className={`w-full rounded-xl bg-canvas select-none focus-visible:outline-2 focus-visible:outline-accent ${
        interactive ? "cursor-grab touch-none active:cursor-grabbing" : ""
      } ${className}`}
    >
      {scene.items.map((item) => {
        const opacity = depthOpacity(item.depth, range);
        switch (item.kind) {
          case "segment": {
            const from = toSvg(viewport, item.from);
            const to = toSvg(viewport, item.to);
            return (
              <line
                key={item.id}
                x1={from.x}
                y1={from.y}
                x2={to.x}
                y2={to.y}
                className={STROKE[item.tone]}
                strokeWidth={WIDTH[item.tone]}
                strokeDasharray={item.dashed ? "5 4" : undefined}
                strokeDashoffset={item.dashed && item.piece ? item.piece.offset * svgScale(viewport) : undefined}
                // Pieces of a split segment meet end to end; round caps would overlap at each joint.
                strokeLinecap={item.piece ? "butt" : "round"}
                opacity={opacity}
              />
            );
          }
          case "arrowhead":
            return <polygon key={item.id} points={arrowheadPoints(toSvg(viewport, item.tip), item.direction)} className={FILL[item.tone]} opacity={opacity} />;
          case "polyline":
            return (
              <polyline
                key={item.id}
                points={item.points.map((p) => toSvg(viewport, p)).map((p) => `${p.x},${p.y}`).join(" ")}
                className={`fill-none ${STROKE[item.tone]}`}
                strokeWidth={1.5}
                opacity={opacity}
              />
            );
          case "point": {
            const at = toSvg(viewport, item.at);
            return <circle key={item.id} cx={at.x} cy={at.y} r={item.tone === "grid" ? 1.5 : 3.5} className={FILL[item.tone]} opacity={opacity} />;
          }
          case "label": {
            const at = toSvg(viewport, item.at);
            return (
              <text
                key={item.id}
                x={at.x}
                y={at.y}
                dy={4}
                textAnchor="middle"
                className={`${item.tone === "axis" ? "fill-muted text-[11px] italic" : `${FILL[item.tone]} text-[13px] font-semibold`} stroke-canvas`}
                strokeWidth={3}
                paintOrder="stroke"
              >
                {item.text}
              </text>
            );
          }
        }
      })}
    </svg>
  );
}
