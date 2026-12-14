import { applyCameraCommand, type CameraCommand, type CameraState } from "@/lib/visualization/camera";

const BUTTONS: readonly { command: CameraCommand; label: string; text: string }[] = [
  { command: "left", label: "Rotate left", text: "←" },
  { command: "right", label: "Rotate right", text: "→" },
  { command: "up", label: "Tilt up", text: "↑" },
  { command: "down", label: "Tilt down", text: "↓" },
  { command: "zoom-in", label: "Zoom in", text: "+" },
  { command: "zoom-out", label: "Zoom out", text: "−" },
];

const BUTTON =
  "inline-flex size-9 items-center justify-center rounded-lg border border-line text-sm text-fg hover:bg-canvas focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent";

/** Buttons for every camera move, so nothing depends on dragging or a mouse wheel. */
export function CameraControls({ onCamera }: { onCamera: (update: (camera: CameraState) => CameraState) => void }) {
  return (
    <div className="flex flex-col gap-1.5">
      <div role="group" aria-label="Camera" className="flex flex-wrap items-center gap-1.5">
        {BUTTONS.map((button) => (
          <button
            key={button.command}
            type="button"
            aria-label={button.label}
            title={button.label}
            onClick={() => onCamera((camera) => applyCameraCommand(camera, button.command))}
            className={BUTTON}
          >
            {button.text}
          </button>
        ))}
        <button
          type="button"
          onClick={() => onCamera((camera) => applyCameraCommand(camera, "reset"))}
          className="rounded-lg px-3 py-2 text-sm text-muted hover:bg-canvas hover:text-fg focus-visible:outline-2 focus-visible:outline-accent"
        >
          Reset view
        </button>
      </div>
      <p className="text-xs text-muted">Drag the drawing to rotate, scroll to zoom, or focus it and use the arrow keys, + and −, and 0 to reset.</p>
    </div>
  );
}
