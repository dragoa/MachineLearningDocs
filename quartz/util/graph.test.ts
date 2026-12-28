import test, { describe } from "node:test"
import assert from "node:assert"
import { Body, buildGraph, groupOf, neighbourhood, place, wrap } from "./graph"

const index = {
  index: { title: "Home", links: ["b/two", "a/x/one", "a/x/"] },
  "a/x/one": { title: "One", links: ["b/two", "missing", "a/x/one"] },
  "a/x/index": { title: "X" },
  "b/two": { title: "Two", links: ["a/x/one"] },
  "b/alone": { title: "Alone" },
  "b/index": { title: "B" },
  "tags/index": { title: "Tags" },
}

describe("graph data", () => {
  test("groups notes by folder", () => {
    assert.strictEqual(groupOf("index"), "")
    assert.strictEqual(groupOf("a/one"), "a")
    assert.strictEqual(groupOf("a/x/y/one"), "a/x")
    assert.strictEqual(groupOf("_extras/todo/one"), "_extras")
  })

  test("keeps notes in home page order, without tags and unused folder lists", () => {
    const { nodes, links } = buildGraph(index)
    assert.deepStrictEqual(
      nodes.map((n) => n.id),
      ["b/two", "a/x/one", "a/x/index", "index", "b/alone"],
    )
    assert.strictEqual(links.length, 4)
  })

  test("neighbourhood leaves out the home page", () => {
    const near = neighbourhood(buildGraph(index), "a/x/one")
    assert.deepStrictEqual(near.nodes.map((n) => n.id).sort(), ["a/x/one", "b/two"])
    assert.strictEqual(near.links.length, 1)
  })

  test("wraps long titles", () => {
    assert.deepStrictEqual(wrap("Tensor", 10, 2), ["Tensor"])
    assert.deepStrictEqual(wrap("Building Blocks of Neural Networks", 16, 2), [
      "Building Blocks",
      "of Neural…",
    ])
  })
})

describe("graph positions", () => {
  const make = (count: number): Body[] =>
    Array.from({ length: count }, (_, i) => ({
      x: 600,
      y: 350,
      half: 55,
      above: 12,
      below: 36,
      group: i ? `group ${i % 5}` : "",
      fixed: i === 0,
    }))

  test("names do not overlap and stay inside", () => {
    const bodies = make(40)
    const links = bodies.slice(1).map((_, i): [number, number] => [i, (i * 7) % 40])
    place(bodies, links, 1200, 700, true)
    for (const [i, a] of bodies.entries()) {
      assert.ok(a.x >= a.half - 1 && a.x <= 1200 - a.half + 1)
      assert.ok(a.y >= a.above - 1 && a.y <= 700 - a.below + 1)
      for (const b of bodies.slice(i + 1)) {
        const apart = Math.abs(a.x - b.x) > a.half + b.half - 3
        const [top, bottom] = a.y < b.y ? [a, b] : [b, a]
        assert.ok(apart || bottom.y - top.y > top.below + bottom.above - 3)
      }
    }
  })

  test("a note with no links stays in the centre", () => {
    const [only] = make(1)
    place([only], [], 250, 200, false)
    assert.deepStrictEqual([only.x, only.y], [600, 350])
  })
})
