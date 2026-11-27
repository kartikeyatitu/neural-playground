import { BellIcon, SearchIcon, UserIcon } from "@/components/ui/icons";
import { Brand } from "./Brand";
import { MobileNavButton } from "./MobileNavButton";
import { PageTitle } from "./PageTitle";

/**
 * Full-width workspace header. Search and notifications are visual affordances only:
 * they are rendered disabled so nobody can mistake them for working features.
 */
export function Header() {
  return (
    <header className="sticky top-0 z-20 flex h-16 shrink-0 items-center gap-2 border-b border-line bg-content px-4 sm:gap-3 sm:px-6">
      <MobileNavButton />
      <Brand />

      <div className="hidden items-center gap-3 md:flex">
        <span aria-hidden="true" className="h-6 w-px bg-line" />
        <PageTitle />
      </div>

      <div className="ml-auto flex shrink-0 items-center sm:gap-2">
        <button
          type="button"
          disabled
          aria-label="Search (coming soon)"
          className="rounded-lg p-2 text-muted disabled:cursor-not-allowed"
        >
          <SearchIcon />
        </button>

        <button
          type="button"
          disabled
          aria-label="Notifications (coming soon)"
          className="rounded-lg p-2 text-muted disabled:cursor-not-allowed"
        >
          <BellIcon />
        </button>

        <span
          role="img"
          aria-label="Profile placeholder"
          className="ml-1 flex size-9 items-center sm:size-10 justify-center rounded-full bg-surface text-muted"
        >
          <UserIcon className="size-[18px]" />
        </span>
      </div>
    </header>
  );
}
