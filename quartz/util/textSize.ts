export const DEFAULT_SIZE = 100
export const MIN_SIZE = 80
export const MAX_SIZE = 150
const STEP = 10

/** The size in the storage of the browser, or the default when missing or broken. */
export function readSize(stored: string | null): number {
  const size = Number(stored)
  const valid = size >= MIN_SIZE && size <= MAX_SIZE && size % STEP === 0
  return valid ? size : DEFAULT_SIZE
}

/** One step bigger (+1) or smaller (-1), inside the limits. */
export function changeSize(size: number, direction: number): number {
  return Math.min(MAX_SIZE, Math.max(MIN_SIZE, size + direction * STEP))
}
