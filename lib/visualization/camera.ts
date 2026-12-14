/**
 * Pure camera maths for viewing a 3D scene: orbit (yaw and pitch) and zoom, with limits.
 * No events and no React: renderers turn pointer, wheel and key input into the deltas below.
 *
 * World axes: x right, y up, z towards the viewer at the default orientation (yaw = pitch = 0).
 * Yaw turns the scene about the vertical y axis; pitch tilts it about the horizontal x axis.
 */

export interface CameraState {
  /** Radians, kept in (−π, π]. */
  yaw: number;
  /** Radians, clamped so the view never flips over the pole. */
  pitch: number;
  /** Scale factor, 1 = default size. */
  zoom: number;
}

export const CAMERA_LIMITS = {
  /** Just short of straight up or down (±90°), where yaw would become meaningless. */
  pitch: { min: -Math.PI / 2 + 0.01, max: Math.PI / 2 - 0.01 },
  zoom: { min: 0.5, max: 4 },
} as const;

/** A three-quarter view that shows all three axes. */
export const DEFAULT_CAMERA: CameraState = { yaw: (-35 * Math.PI) / 180, pitch: (25 * Math.PI) / 180, zoom: 1 };

/** Radians of rotation per pixel dragged. */
export const DRAG_SENSITIVITY = 0.01;
/** Wheel units per natural-log step of zoom: exp(−deltaY × this). */
export const WHEEL_SENSITIVITY = 0.0015;
/** Radians per arrow-key press, and zoom factor per zoom key press. */
export const KEY_STEPS = { angle: (10 * Math.PI) / 180, zoom: 1.2 } as const;

const clamp = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value));

/** Wraps an angle into (−π, π]. */
export function wrapAngle(angle: number): number {
  const turns = Math.round(angle / (2 * Math.PI));
  let wrapped = angle - turns * 2 * Math.PI;
  if (wrapped <= -Math.PI) wrapped += 2 * Math.PI;
  return wrapped;
}

/** Brings any camera within limits. Non-finite values fall back to the default for that field. */
export function clampCamera(camera: CameraState): CameraState {
  return {
    yaw: Number.isFinite(camera.yaw) ? wrapAngle(camera.yaw) : DEFAULT_CAMERA.yaw,
    pitch: Number.isFinite(camera.pitch) ? clamp(camera.pitch, CAMERA_LIMITS.pitch.min, CAMERA_LIMITS.pitch.max) : DEFAULT_CAMERA.pitch,
    zoom:
      Number.isFinite(camera.zoom) && camera.zoom > 0
        ? clamp(camera.zoom, CAMERA_LIMITS.zoom.min, CAMERA_LIMITS.zoom.max)
        : DEFAULT_CAMERA.zoom,
  };
}

export function resetCamera(): CameraState {
  return DEFAULT_CAMERA;
}

/** Turn by yaw and pitch deltas (radians). Non-finite deltas leave the camera unchanged. */
export function orbit(camera: CameraState, deltaYaw: number, deltaPitch: number): CameraState {
  if (!Number.isFinite(deltaYaw) || !Number.isFinite(deltaPitch)) return camera;
  return clampCamera({ ...camera, yaw: camera.yaw + deltaYaw, pitch: camera.pitch + deltaPitch });
}

/** Multiply the zoom by `factor`. Factors that are not positive and finite are ignored. */
export function zoomBy(camera: CameraState, factor: number): CameraState {
  if (!Number.isFinite(factor) || factor <= 0) return camera;
  return clampCamera({ ...camera, zoom: camera.zoom * factor });
}

/** A pointer drag of (dx, dy) pixels: right turns the scene right, down tilts it towards the viewer. */
export function dragToCamera(camera: CameraState, dx: number, dy: number, sensitivity = DRAG_SENSITIVITY): CameraState {
  return orbit(camera, dx * sensitivity, dy * sensitivity);
}

/** A wheel step: negative deltaY (scroll up) zooms in. Smooth on trackpads, symmetric in and out. */
export function wheelToCamera(camera: CameraState, deltaY: number, sensitivity = WHEEL_SENSITIVITY): CameraState {
  if (!Number.isFinite(deltaY)) return camera;
  return zoomBy(camera, Math.exp(-deltaY * sensitivity));
}

export type CameraCommand = "left" | "right" | "up" | "down" | "zoom-in" | "zoom-out" | "reset";

/** Buttons and arrow keys. */
export function applyCameraCommand(camera: CameraState, command: CameraCommand): CameraState {
  switch (command) {
    case "left":
      return orbit(camera, -KEY_STEPS.angle, 0);
    case "right":
      return orbit(camera, KEY_STEPS.angle, 0);
    case "up":
      return orbit(camera, 0, -KEY_STEPS.angle);
    case "down":
      return orbit(camera, 0, KEY_STEPS.angle);
    case "zoom-in":
      return zoomBy(camera, KEY_STEPS.zoom);
    case "zoom-out":
      return zoomBy(camera, 1 / KEY_STEPS.zoom);
    case "reset":
      return resetCamera();
  }
}
