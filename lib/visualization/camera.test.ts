import { describe, expect, it } from "vitest";
import {
  CAMERA_LIMITS,
  DEFAULT_CAMERA,
  applyCameraCommand,
  clampCamera,
  dragToCamera,
  orbit,
  resetCamera,
  wheelToCamera,
  wrapAngle,
  zoomBy,
  type CameraState,
} from "./camera";

const start: CameraState = { yaw: 0, pitch: 0, zoom: 1 };

describe("wrapAngle", () => {
  it("keeps angles in (−π, π]", () => {
    expect(wrapAngle(0)).toBe(0);
    expect(wrapAngle(Math.PI)).toBeCloseTo(Math.PI, 12);
    expect(wrapAngle(-Math.PI)).toBeCloseTo(Math.PI, 12);
    expect(wrapAngle(3 * Math.PI)).toBeCloseTo(Math.PI, 12);
    expect(wrapAngle(2 * Math.PI)).toBeCloseTo(0, 12);
    expect(wrapAngle(-0.5)).toBe(-0.5);
    expect(wrapAngle(7)).toBeCloseTo(7 - 2 * Math.PI, 12);
  });
});

describe("clampCamera", () => {
  it("clamps pitch and zoom to their limits", () => {
    expect(clampCamera({ yaw: 0, pitch: 2, zoom: 1 }).pitch).toBe(CAMERA_LIMITS.pitch.max);
    expect(clampCamera({ yaw: 0, pitch: -2, zoom: 1 }).pitch).toBe(CAMERA_LIMITS.pitch.min);
    expect(clampCamera({ yaw: 0, pitch: 0, zoom: 100 }).zoom).toBe(CAMERA_LIMITS.zoom.max);
    expect(clampCamera({ yaw: 0, pitch: 0, zoom: 0.01 }).zoom).toBe(CAMERA_LIMITS.zoom.min);
  });

  it("keeps pitch short of the poles, so the view never flips", () => {
    expect(CAMERA_LIMITS.pitch.max).toBeLessThan(Math.PI / 2);
    expect(CAMERA_LIMITS.pitch.min).toBeGreaterThan(-Math.PI / 2);
  });

  it("replaces non-finite or impossible values with the defaults", () => {
    expect(clampCamera({ yaw: Number.NaN, pitch: Number.POSITIVE_INFINITY, zoom: -1 })).toEqual(DEFAULT_CAMERA);
    expect(clampCamera({ yaw: 0.2, pitch: 0.1, zoom: 0 }).zoom).toBe(DEFAULT_CAMERA.zoom);
  });
});

describe("orbit and zoom", () => {
  it("adds yaw and pitch deltas", () => {
    expect(orbit(start, 0.5, -0.25)).toEqual({ yaw: 0.5, pitch: -0.25, zoom: 1 });
  });

  it("ignores non-finite deltas and factors", () => {
    expect(orbit(start, Number.NaN, 0)).toBe(start);
    expect(zoomBy(start, 0)).toBe(start);
    expect(zoomBy(start, -2)).toBe(start);
    expect(zoomBy(start, Number.POSITIVE_INFINITY)).toBe(start);
  });

  it("multiplies zoom within limits", () => {
    expect(zoomBy(start, 2).zoom).toBe(2);
    expect(zoomBy(start, 100).zoom).toBe(CAMERA_LIMITS.zoom.max);
  });

  it("never changes the input camera", () => {
    const camera = Object.freeze({ ...start });
    orbit(camera, 1, 1);
    zoomBy(camera, 2);
    expect(camera).toEqual(start);
  });
});

describe("interaction deltas", () => {
  it("turns a drag into rotation: 100 px right = 1 radian of yaw", () => {
    expect(dragToCamera(start, 100, 0).yaw).toBeCloseTo(1, 12);
    expect(dragToCamera(start, 0, 10_000).pitch).toBe(CAMERA_LIMITS.pitch.max);
  });

  it("turns the wheel into zoom, symmetrically", () => {
    // Scrolling up by 100 units zooms by exp(0.15).
    expect(wheelToCamera(start, -100).zoom).toBeCloseTo(Math.exp(0.15), 12);
    expect(wheelToCamera(wheelToCamera(start, -100), 100).zoom).toBeCloseTo(1, 12);
    expect(wheelToCamera(start, Number.NaN)).toBe(start);
  });

  it("supports buttons and arrow keys", () => {
    const left = applyCameraCommand(start, "left");
    expect(applyCameraCommand(left, "right").yaw).toBeCloseTo(0, 12);
    expect(applyCameraCommand(applyCameraCommand(start, "zoom-in"), "zoom-out").zoom).toBeCloseTo(1, 12);
    let camera = start;
    for (let k = 0; k < 50; k++) camera = applyCameraCommand(camera, "up");
    expect(camera.pitch).toBe(CAMERA_LIMITS.pitch.min);
    expect(applyCameraCommand(camera, "reset")).toEqual(DEFAULT_CAMERA);
    expect(resetCamera()).toEqual(DEFAULT_CAMERA);
  });
});
