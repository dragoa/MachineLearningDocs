import test, { describe } from "node:test"
import assert from "node:assert"
import { Element, Root } from "hast"
import { findSections } from "./graphSections"

const element = (tagName: string, text: string, id?: string): Element => ({
  type: "element",
  tagName,
  properties: id ? { id } : {},
  children: [{ type: "text", value: text }],
})
const page = (...children: Element[]): Root => ({ type: "root", children })

const notes = [
  { slug: "a/one", title: "One", tree: page(element("h2", "4. Experts (MoE)", "4-experts-moe")) },
  { slug: "a/two", title: "Two", tree: page(element("p", "Here we use a MoE.")) },
  { slug: "a/three", title: "Three", tree: page(element("p", "MoEs and inexperts")) },
  { slug: "a/index", title: "A", tree: page(element("p", "Experts")) },
  { slug: "b/four", title: "Four", tree: page(element("p", "Experts")) },
]

describe("graph topics", () => {
  test("links the note that explains it and the ones of the folder that mention it", () => {
    const topic = { name: "Experts", note: "One", section: "4. Experts (MoE)", also: ["MoE"] }
    assert.deepStrictEqual(findSections(notes, [topic]), {
      sections: [{ id: "a/one#4-experts-moe", title: "Experts", from: ["a/two"] }],
      missing: [],
    })
  })

  test("reports a section that is not there", () => {
    const topic = { name: "Experts", note: "One", section: "Old title" }
    assert.deepStrictEqual(findSections(notes, [topic]), { sections: [], missing: [topic] })
  })
})
