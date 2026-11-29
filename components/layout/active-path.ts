/**
 * How a navigation item decides it is active.
 * "exact": only its own URL. "prefix": its URL and everything below it,
 * so "/learn" stays active on "/learn/tokenization/experiment".
 */
export type MatchMode = "exact" | "prefix";

export function isPathActive(pathname: string, href: string, match: MatchMode): boolean {
  if (pathname === href) return true;
  return match === "prefix" && pathname.startsWith(`${href}/`);
}
