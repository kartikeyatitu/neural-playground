import { describe, expect, it } from "vitest";
import {
  BYTES_PER_VALUE,
  CELL_LIMIT,
  clampInteger,
  formatBytes,
  memoryBytes,
  parameterCount,
  parseCellValue,
  resizeTable,
  seededTable,
  setCell,
} from "./table";

describe("sizes and memory", () => {
  it("counts V × d parameters", () => {
    expect(parameterCount(7, 4)).toBe(28);
    expect(parameterCount(50_000, 768)).toBe(38_400_000);
  });

  it("computes memory for FP32 and FP16", () => {
    expect(memoryBytes(7, 4, BYTES_PER_VALUE.fp32)).toBe(112);
    expect(memoryBytes(50_000, 768, BYTES_PER_VALUE.fp32)).toBe(153_600_000);
    expect(memoryBytes(50_000, 768, BYTES_PER_VALUE.fp16)).toBe(76_800_000);
  });

  it("rejects sizes that are not positive whole numbers", () => {
    expect(() => parameterCount(0, 4)).toThrow(RangeError);
    expect(() => parameterCount(7, 1.5)).toThrow(RangeError);
    expect(() => parameterCount(Number.NaN, 4)).toThrow(RangeError);
  });

  it("formats bytes in decimal units", () => {
    expect(formatBytes(112)).toBe("112 bytes");
    expect(formatBytes(1_536)).toBe("1.5 kB");
    expect(formatBytes(153_600_000)).toBe("153.6 MB");
    expect(formatBytes(2_097_152_000)).toBe("2.1 GB");
  });
});

describe("clampInteger", () => {
  it("rounds and clamps, treating non-numbers as the minimum", () => {
    expect(clampInteger(5.6, 2, 12)).toBe(6);
    expect(clampInteger(99, 2, 12)).toBe(12);
    expect(clampInteger(-3, 2, 12)).toBe(2);
    expect(clampInteger(Number.NaN, 2, 12)).toBe(2);
  });
});

describe("parseCellValue", () => {
  it("accepts ordinary decimal numbers, including a typographic minus", () => {
    expect(parseCellValue("0.5")).toBe(0.5);
    expect(parseCellValue(" -0.25 ")).toBe(-0.25);
    expect(parseCellValue("−0.4")).toBe(-0.4);
    expect(parseCellValue(".5")).toBe(0.5);
    expect(parseCellValue("3.")).toBe(3);
  });

  it("rejects half-typed and non-numeric input", () => {
    for (const raw of ["", "-", ".", "abc", "1e3", "0x10", "1.2.3", "Infinity", "--1"]) {
      expect(parseCellValue(raw), raw).toBeNull();
    }
  });

  it("clamps to the cell limit", () => {
    expect(parseCellValue("1000")).toBe(CELL_LIMIT);
    expect(parseCellValue("-1000")).toBe(-CELL_LIMIT);
  });

  it("accepts a custom limit, leaving the default unchanged", () => {
    expect(parseCellValue("7", 5)).toBe(5);
    expect(parseCellValue("-7", 5)).toBe(-5);
    expect(parseCellValue("4.5", 5)).toBe(4.5);
    expect(parseCellValue("7")).toBe(7);
  });
});

describe("setCell", () => {
  const table = [
    [1, 2],
    [3, 4],
  ];

  it("returns a changed copy and leaves the original alone", () => {
    expect(setCell(table, 1, 0, 9)).toEqual([
      [1, 2],
      [9, 4],
    ]);
    expect(table).toEqual([
      [1, 2],
      [3, 4],
    ]);
  });

  it("rejects cells outside the table and non-finite values", () => {
    expect(() => setCell(table, 2, 0, 1)).toThrow(RangeError);
    expect(() => setCell(table, 0, -1, 1)).toThrow(RangeError);
    expect(() => setCell(table, 0, 0, Number.POSITIVE_INFINITY)).toThrow(RangeError);
  });
});

describe("seededTable", () => {
  it("has the requested shape and values in [−0.5, 0.5] with two decimals", () => {
    const table = seededTable(12, 16);
    expect(table).toHaveLength(12);
    for (const row of table) {
      expect(row).toHaveLength(16);
      for (const value of row) {
        expect(Math.abs(value)).toBeLessThanOrEqual(0.5);
        expect(Math.round(value * 100) / 100).toBe(value);
        expect(Object.is(value, -0)).toBe(false);
      }
    }
  });

  it("is repeatable, and a smaller table is the top-left corner of a larger one only when widths match", () => {
    expect(seededTable(3, 4)).toEqual(seededTable(3, 4));
    expect(seededTable(5, 4).slice(0, 3)).toEqual(seededTable(3, 4));
    expect(seededTable(3, 4, 2)).not.toEqual(seededTable(3, 4, 1));
  });
});

describe("resizeTable", () => {
  const base = [
    [1, 2],
    [3, 4],
  ];

  it("keeps the original block and fills new cells with seeded values", () => {
    const { values, fromBase } = resizeTable(base, 3, 3);
    expect(values[0]?.slice(0, 2)).toEqual([1, 2]);
    expect(values[1]?.slice(0, 2)).toEqual([3, 4]);
    expect(values[2]).toEqual(seededTable(3, 3)[2]);
    expect(values[0]?.[2]).toBe(seededTable(3, 3)[0]?.[2]);
    expect(fromBase).toEqual([
      [true, true, false],
      [true, true, false],
      [false, false, false],
    ]);
  });

  it("crops when the new size is smaller", () => {
    expect(resizeTable(base, 1, 1)).toEqual({ values: [[1]], fromBase: [[true]] });
  });
});
