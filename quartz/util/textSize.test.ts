import test, { describe } from "node:test"
import assert from "node:assert"
import { changeSize, DEFAULT_SIZE, MAX_SIZE, MIN_SIZE, readSize } from "./textSize"

describe("textSize", () => {
  test("reads a saved size", () => {
    assert.strictEqual(readSize("120"), 120)
  })

  test("falls back to the default", () => {
    for (const stored of [null, "", "big", "0", "-100", "125", "1000", "NaN"]) {
      assert.strictEqual(readSize(stored), DEFAULT_SIZE, `stored: ${stored}`)
    }
  })

  test("goes up and down by one step, and stops at the limits", () => {
    assert.strictEqual(changeSize(100, 1), 110)
    assert.strictEqual(changeSize(100, -1), 90)
    assert.strictEqual(changeSize(MAX_SIZE, 1), MAX_SIZE)
    assert.strictEqual(changeSize(MIN_SIZE, -1), MIN_SIZE)
  })
})
