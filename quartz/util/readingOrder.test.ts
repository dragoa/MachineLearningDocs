import test, { describe } from "node:test"
import assert from "node:assert"
import { FullSlug, SimpleSlug } from "./path"
import {
  Note,
  previousAndNext,
  sortFolderPage,
  sortSidebar,
  updateReadingOrder,
} from "./readingOrder"

const note = (slug: string, links: string[] = []): Note => ({
  slug: slug as FullSlug,
  links: links as SimpleSlug[],
  frontmatter: { title: slug.split("/").pop() },
})

const notes = [
  note("index", ["a/why", "a/tensor", "b/other"]),
  note("a/index"),
  note("a/lecture-10"),
  note("a/lecture-2"),
  note("a/tensor"),
  note("a/why"),
  note("a/sub/deep"),
  note("b/other"),
]
const around = (slug: string) => {
  const { previous, next } = previousAndNext(slug as FullSlug, notes)
  return [previous?.slug, next?.slug]
}

describe("previousAndNext", () => {
  test("follows the order of the links on the home page", () => {
    assert.deepStrictEqual(around("a/why"), [undefined, "a/tensor"])
  })
  test("puts notes that are not on the home page last, in natural order", () => {
    assert.deepStrictEqual(around("a/tensor"), ["a/why", "a/lecture-2"])
    assert.deepStrictEqual(around("a/lecture-10"), ["a/lecture-2", undefined])
  })
  test("stays inside the folder", () => {
    assert.deepStrictEqual(around("b/other"), [undefined, undefined])
    assert.deepStrictEqual(around("a/sub/deep"), [undefined, undefined])
  })
  test("is empty for the home page, folder pages and unknown pages", () => {
    for (const slug of ["index", "a/index", "tags/x"]) {
      assert.deepStrictEqual(around(slug), [undefined, undefined])
    }
  })
})

describe("folder pages and sidebar", () => {
  const all = [
    note("index", ["x/why", "x/metrics/recall", "x/tuning/", "x/schedulers", "x/metrics/accuracy"]),
    note("x/index"),
    note("x/another"),
    note("x/metrics/index"),
    note("x/metrics/accuracy"),
    note("x/metrics/recall"),
    note("x/schedulers"),
    note("x/tuning/index"),
    note("x/why"),
    note("x/unlisted/index"),
  ]
  const listed = ["x/why", "x/metrics/index", "x/tuning/index", "x/schedulers", "x/another"]
  const shuffled = () => all.filter((n) => listed.includes(n.slug!)).reverse()

  test("a folder takes the place of its first linked note", () => {
    updateReadingOrder(all)
    assert.deepStrictEqual(
      shuffled()
        .sort(sortFolderPage)
        .map((n) => n.slug),
      listed,
    )
  })
  test("the sidebar source code works on its own and gives the same order", () => {
    updateReadingOrder(all)
    const sort = new Function("a", "b", `return (${sortSidebar.toString()})(a, b)`)
    const nodes = shuffled().map((n) => ({ slug: n.slug, displayName: n.frontmatter!.title }))
    assert.deepStrictEqual(
      nodes.sort((a, b) => sort(a, b)).map((n) => n.slug),
      listed,
    )
  })
})
