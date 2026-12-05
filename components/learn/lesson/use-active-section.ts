"use client";

import { useEffect, useState } from "react";

/**
 * Distance from the top of the viewport where a section counts as "being read".
 * Matches the sections' `scroll-mt-24` (96px), i.e. where an #anchor jump places the heading,
 * just below the 64px sticky header.
 */
const READING_LINE_PX = 96;

/**
 * The ID of the section currently being read, tracked with IntersectionObserver
 * (no scroll listener, no timers).
 *
 * A section is "in view" when any part of it overlaps a reading band from 96px below the top
 * of the viewport to 45% of its height. The active section is the first in-view one in
 * document order; between sections (only a gap in the band) the previous choice is kept.
 * Direct #hash loads, TOC clicks, refresh and back/forward all scroll natively, and the
 * observer reports the new position; `hashchange` updates the highlight immediately.
 */
export function useActiveSection(ids: readonly string[]): string | null {
  const [activeId, setActiveId] = useState<string | null>(null);
  // A stable string dependency, so a new array with the same IDs doesn't re-subscribe.
  const idsKey = ids.join(" ");

  useEffect(() => {
    const sectionIds = idsKey.split(" ");
    const elements = sectionIds
      .map((id) => document.getElementById(id))
      .filter((element): element is HTMLElement => element !== null);
    if (elements.length === 0) return;

    // Index-aligned with `elements`.
    const inView = elements.map(() => false);

    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          const index = elements.indexOf(entry.target as HTMLElement);
          if (index !== -1) inView[index] = entry.isIntersecting;
        }
        const first = elements[inView.indexOf(true)];
        if (first) setActiveId(first.id);
      },
      { rootMargin: `-${READING_LINE_PX}px 0px -55% 0px` },
    );
    for (const element of elements) observer.observe(element);

    const onHashChange = () => {
      const id = decodeURIComponent(window.location.hash.slice(1));
      if (sectionIds.includes(id)) setActiveId(id);
    };
    window.addEventListener("hashchange", onHashChange);

    // Runs on unmount and when the route is hidden by <Activity> (Cache Components).
    return () => {
      observer.disconnect();
      window.removeEventListener("hashchange", onHashChange);
    };
  }, [idsKey]);

  return activeId;
}
