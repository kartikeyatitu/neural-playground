import { useSyncExternalStore } from "react";

const subscribe = (onChange: () => void) => {
  window.addEventListener("hashchange", onChange);
  return () => window.removeEventListener("hashchange", onChange);
};
const readHash = () => decodeURIComponent(window.location.hash.slice(1));
const serverHash = () => "";

/**
 * The URL hash without "#", kept in sync with the address bar, so a lab's selected explorer can
 * be linked to and the back button works. Empty during server rendering.
 */
export function useLocationHash(): string {
  return useSyncExternalStore(subscribe, readHash, serverHash);
}
