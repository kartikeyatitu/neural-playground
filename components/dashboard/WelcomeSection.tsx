export function WelcomeSection() {
  return (
    <section aria-labelledby="welcome-heading" className="flex flex-col gap-3">
      <h1
        id="welcome-heading"
        className="text-3xl font-semibold tracking-tight text-fg sm:text-4xl"
      >
        Understand how LLMs work, then build with them.
      </h1>
      <p className="max-w-2xl text-base text-muted sm:text-lg">
        Explore the architecture behind modern language models, then learn to prompt and engineer applications on top of them.
      </p>
    </section>
  );
}
