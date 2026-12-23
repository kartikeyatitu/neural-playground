/**
 * Immutable operations on lists of items with stable string IDs, shared by the Prompting Techniques
 * editors (demonstrations, contrastive examples, task steps). Every function returns a new array and
 * leaves its input unchanged; unchanged items are reused, not copied.
 */

// #region list-ops
/** Anything with a stable identity that survives edits and reordering. */
export interface Identified {
  readonly id: string;
}

/** Replaces the item with `id` by `update(item)`; other items are returned as they are. */
export function updateItem<T extends Identified>(items: readonly T[], id: string, update: (item: T) => T): T[] {
  return items.map((item) => (item.id === id ? update(item) : item));
}

export function removeItem<T extends Identified>(items: readonly T[], id: string): T[] {
  return items.filter((item) => item.id !== id);
}

/** Swaps an item with its neighbour. Moving past either end, or an unknown id, returns an unchanged copy. */
export function moveItem<T extends Identified>(items: readonly T[], id: string, direction: -1 | 1): T[] {
  const from = items.findIndex((item) => item.id === id);
  const to = from + direction;
  if (from === -1 || to < 0 || to >= items.length) return [...items];
  const next = [...items];
  [next[from], next[to]] = [next[to] as T, next[from] as T];
  return next;
}

/** 1-based position of `id`, or 0 when it is not in the list. */
export function positionOf(items: readonly Identified[], id: string): number {
  return items.findIndex((item) => item.id === id) + 1;
}
// #endregion
