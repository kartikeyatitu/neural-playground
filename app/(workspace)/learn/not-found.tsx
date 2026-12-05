import Link from "next/link";

/** Rendered when a module route calls notFound(), e.g. /learn/unknown-module. */
export default function ModuleNotFound() {
  return (
    <div className="mx-auto flex w-full max-w-3xl flex-col items-start gap-4 px-4 py-16 sm:px-6 lg:px-10">
      <p className="font-mono text-sm text-muted">404</p>
      <h1 className="text-3xl font-semibold tracking-tight text-fg">Module not found</h1>
      <p className="text-base text-muted">
        There is no learning module at this address. It may have been renamed, or the link
        may be mistyped.
      </p>
      <Link
        href="/learn"
        className="mt-2 rounded-lg border border-line px-4 py-2 text-sm font-medium text-fg hover:bg-surface focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
      >
        Browse all modules
      </Link>
    </div>
  );
}
