"use client";

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { CloseIcon } from "@/components/ui/icons";

/** Matches Tailwind's `lg` breakpoint, where the sidebar becomes persistent. */
const DESKTOP_QUERY = "(min-width: 64rem)";

interface DrawerContextValue {
  isOpen: boolean;
  open: () => void;
  close: () => void;
}

const DrawerContext = createContext<DrawerContextValue>({
  isOpen: false,
  open: () => {},
  close: () => {},
});

/** Lets the header menu button and sidebar links control the mobile drawer. */
export function useWorkspaceDrawer(): DrawerContextValue {
  return useContext(DrawerContext);
}

interface WorkspaceShellProps {
  brand: ReactNode;
  sidebar: ReactNode;
  header: ReactNode;
  children: ReactNode;
}

/**
 * Responsive frame of the workspace: full-width header on top, sidebar and content below.
 * Desktop (lg+): persistent sidebar column. Below lg: the same sidebar inside a modal drawer.
 * All props are rendered by Server Components and passed in, so only this frame and the
 * drawer state ship as client JavaScript.
 */
export function WorkspaceShell({ brand, sidebar, header, children }: WorkspaceShellProps) {
  const [isOpen, setIsOpen] = useState(false);
  const dialogRef = useRef<HTMLDialogElement>(null);

  const open = useCallback(() => setIsOpen(true), []);
  const close = useCallback(() => setIsOpen(false), []);

  // Sync React state to the native dialog. showModal() gives us focus trapping,
  // Escape to close, an inert background and focus restoration for free.
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (isOpen && !dialog.open) dialog.showModal();
    if (!isOpen && dialog.open) dialog.close();
  }, [isOpen]);

  // If the viewport grows to desktop while the drawer is open, close it so the
  // page is not left behind an invisible modal.
  useEffect(() => {
    const media = window.matchMedia(DESKTOP_QUERY);
    const handleChange = (event: MediaQueryListEvent) => {
      if (event.matches) setIsOpen(false);
    };
    media.addEventListener("change", handleChange);
    return () => media.removeEventListener("change", handleChange);
  }, []);

  const drawer = useMemo(() => ({ isOpen, open, close }), [isOpen, open, close]);

  return (
    <DrawerContext.Provider value={drawer}>
      <a
        href="#main-content"
        className="sr-only rounded-lg bg-accent px-4 py-2 text-sm font-medium text-white focus:not-sr-only focus:fixed focus:top-3 focus:left-3 focus:z-50"
      >
        Skip to content
      </a>

      <div className="flex min-h-dvh flex-col bg-content">
        {header}

        <div className="flex flex-1">
          <aside
            aria-label="Sidebar"
            className="sticky top-16 hidden h-[calc(100dvh-4rem)] w-72 shrink-0 border-r border-line bg-sidebar lg:block"
          >
            {sidebar}
          </aside>

          <main id="main-content" tabIndex={-1} className="min-w-0 flex-1 focus:outline-none">
            {children}
          </main>
        </div>
      </div>

      <dialog
        ref={dialogRef}
        id="workspace-drawer"
        aria-label="Navigation"
        onClose={close}
        onClick={(event) => {
          // A click on the dialog element itself (not its content) is a click on the backdrop.
          if (event.target === event.currentTarget) close();
        }}
        className="m-0 h-dvh max-h-dvh w-72 max-w-[85vw] border-0 border-r border-line bg-sidebar p-0 text-fg backdrop:bg-black/60 lg:hidden"
      >
        <div className="flex h-full flex-col">
          <div className="flex h-16 shrink-0 items-center justify-between gap-3 border-b border-line px-4">
            {brand}
            <button
              type="button"
              onClick={close}
              aria-label="Close navigation"
              className="rounded-lg p-2 text-muted hover:bg-surface hover:text-fg focus-visible:outline-2 focus-visible:outline-accent"
            >
              <CloseIcon />
            </button>
          </div>
          <div className="min-h-0 flex-1">{sidebar}</div>
        </div>
      </dialog>
    </DrawerContext.Provider>
  );
}
