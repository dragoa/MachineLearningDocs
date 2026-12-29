import test, { describe } from "node:test"
import assert from "node:assert"
import { Body, buildGraph, groupOf, neighbourhood, place, topicsAt, wrap } from "./graph"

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

  test("adds the linked sections", () => {
    const sections = [{ id: "a/x/one#idea", title: "Idea", from: ["b/two", "missing"] }]
    const { nodes, links } = buildGraph(index, sections)
    const node = nodes.find((n) => n.id === "a/x/one#idea")
    assert.deepStrictEqual([node?.section, node?.group, node?.degree], [true, "a/x", 2])
    assert.strictEqual(links.length, 6)
  })

  test("neighbourhood leaves out the home page", () => {
    const near = neighbourhood(buildGraph(index), "a/x/one")
    assert.deepStrictEqual(near.nodes.map((n) => n.id).sort(), ["a/x/one", "b/two"])
    assert.strictEqual(near.links.length, 1)
  })

  test("a crowded neighbourhood keeps only its own topics", () => {
    const topic = (id: string) => ({ id, title: id, from: ["a/x/one", "b/two"] })
    const sections = [topic("a/x/one#own"), ...[..."abcdefghijkl"].map((c) => topic(`b/two#${c}`))]
    const near = neighbourhood(buildGraph(index, sections), "a/x/one")
    assert.deepStrictEqual(near.nodes.map((n) => n.id).sort(), ["a/x/one", "a/x/one#own", "b/two"])
  })

  test("finds the topic being read", () => {
    const topic = (id: string, title: string) => ({ id, title, from: [] })
    const graph = buildGraph(index, [
      topic("b/two#sft", "SFT"),
      topic("b/two#lora", "LoRA"),
      topic("b/two#rlhf-1", "RLHF"),
    ])
    const h = (level: number, id: string, text: string) => ({ level, id, text })
    const titles = [
      h(2, "start", "Start"),
      h(2, "sft", "4. Finetuning"),
      h(3, "loss", "The loss"),
      h(3, "lora", "LoRA: few parameters"),
      h(2, "tuning", "5. Tuning"),
      h(3, "rlhf-1", "RLHF, step 1"),
      h(3, "rlhf-2", "RLHF, step 2"),
      h(2, "end", "6. The end"),
    ]
    const read = titles.map((_, i) => [...topicsAt("b/two", titles.slice(0, i + 1), graph)])
    const [sft, lora, rlhf] = [["b/two#sft"], ["b/two#lora"], ["b/two#rlhf-1"]]
    assert.deepStrictEqual(read, [[], sft, sft, lora, [], rlhf, rlhf, []])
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
