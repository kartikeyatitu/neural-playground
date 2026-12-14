"use client";

import { useEffect, useRef, type KeyboardEvent, type PointerEvent } from "react";
import { applyCameraCommand, dragToCamera, wheelToCamera, type CameraCommand, type CameraState } from "@/lib/visualization/camera";
import type { SceneInteraction } from "./SceneSvg";

const KEY_COMMANDS: Record<string, CameraCommand> = {
  ArrowLeft: "left",
  ArrowRight: "right",
  ArrowUp: "up",
  ArrowDown: "down",
  "+": "zoom-in",
  "=": "zoom-in",
  "-": "zoom-out",
  "0": "reset",
};

/**
 * Turns pointer drags, the wheel and keys on a focused drawing into camera updates. The camera
 * maths lives in lib/visualization/camera.ts; this only reads events.
 * The wheel listener is attached natively as non-passive, so zooming does not scroll the page.
 */
export function useOrbitControls(onCamera: (update: (camera: CameraState) => CameraState) => void): SceneInteraction {
  const ref = useRef<SVGSVGElement>(null);
  const last = useRef<{ x: number; y: number } | null>(null);
  const callback = useRef(onCamera);

  useEffect(() => {
    callback.current = onCamera;
  });

  useEffect(() => {
    const svg = ref.current;
    if (!svg) return;
    const onWheel = (event: WheelEvent) => {
      event.preventDefault();
      callback.current((camera) => wheelToCamera(camera, event.deltaY));
    };
    svg.addEventListener("wheel", onWheel, { passive: false });
    return () => svg.removeEventListener("wheel", onWheel);
  }, []);

  return {
    ref,
    onPointerDown: (event: PointerEvent<SVGSVGElement>) => {
      last.current = { x: event.clientX, y: event.clientY };
      event.currentTarget.setPointerCapture(event.pointerId);
    },
    onPointerMove: (event: PointerEvent<SVGSVGElement>) => {
      const previous = last.current;
      if (!previous) return;
      const dx = event.clientX - previous.x;
      const dy = event.clientY - previous.y;
      last.current = { x: event.clientX, y: event.clientY };
      callback.current((camera) => dragToCamera(camera, dx, dy));
    },
    onPointerUp: () => {
      last.current = null;
    },
    onPointerCancel: () => {
      last.current = null;
    },
    onKeyDown: (event: KeyboardEvent<SVGSVGElement>) => {
      const command = KEY_COMMANDS[event.key];
      if (!command) return;
      event.preventDefault();
      callback.current((camera) => applyCameraCommand(camera, command));
    },
  };
}
