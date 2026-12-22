/**
 * Planned topics that are not built yet. Plain text, never links (they have no routes), with a
 * dashed border so they read as "not here yet" without relying on colour.
 */
export function UpcomingTopics({ topics, label }: { topics: readonly string[]; label: string }) {
  if (topics.length === 0) return null;
  return (
    <div className="flex flex-col gap-2">
      <h3 className="text-sm font-medium text-muted">{label}</h3>
      <ul className="flex flex-wrap gap-2" aria-label={label}>
        {topics.map((topic) => (
          <li key={topic} className="rounded-lg border border-dashed border-line px-2.5 py-1 text-sm text-muted">
            {topic}
            <span className="sr-only"> (upcoming)</span>
          </li>
        ))}
      </ul>
    </div>
  );
}
