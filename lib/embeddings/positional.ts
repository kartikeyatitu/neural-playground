/**
 * Positional information for a learned position table: X = E + P, row by row.
 * Each position i adds its own row P[i] to the token embedding at that position.
 */
import { add, type Matrix } from "./vector-math";

export function addPositions(tokenRows: Matrix, positionTable: Matrix): number[][] {
  if (tokenRows.length > positionTable.length) {
    throw new RangeError(`The sequence has ${tokenRows.length} tokens but the position table only covers ${positionTable.length} positions`);
  }
  return tokenRows.map((row, i) => {
    const position = positionTable[i] ?? [];
    if (position.length !== row.length) throw new RangeError("Token and position vectors must have the same dimension");
    return add(row, position); // X[i] = E[t_i] + P[i]
  });
}
