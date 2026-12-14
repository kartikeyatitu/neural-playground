import { formatNumber } from "@/lib/embeddings/vector-math";

/**
 * Where cos θ sits on the −1…1 range. The bar is decorative; the value and its meaning are
 * always given in text as well.
 */
export function CosineScale({ value }: { value: number | null }) {
  const position = value === null ? null : ((value + 1) / 2) * 100;
  return (
    <figure className="flex flex-col gap-2">
      <figcaption className="text-sm text-muted">
        {value === null ? "cos θ is undefined, so it has no place on the scale." : `cos θ = ${formatNumber(value)} on the scale from −1 to 1.`}
      </figcaption>
      <div aria-hidden="true" className="relative mx-2 h-8">
        <div className="absolute top-3.5 right-0 left-0 h-1 rounded-full bg-gradient-to-r from-rose-400/60 via-line to-emerald-400/60" />
        {[0, 50, 100].map((left) => (
          <div key={left} className="absolute top-2 h-4 w-px bg-muted" style={{ left: `${left}%` }} />
        ))}
        {position !== null && (
          <div
            className="absolute top-0.5 size-6 -translate-x-1/2 rounded-full border-2 border-canvas bg-fg shadow"
            style={{ left: `${position}%` }}
          />
        )}
      </div>
      <div className="grid grid-cols-3 text-xs text-muted">
        <span>−1 · opposite</span>
        <span className="text-center">0 · perpendicular</span>
        <span className="text-right">1 · same direction</span>
      </div>
    </figure>
  );
}
