import { Element, ElementContent, Root } from "hast"
import { visit } from "unist-util-visit"
import { Topic } from "../graphTopics"

/** A topic of quartz/graphTopics.ts, ready for the graph. */
export interface GraphSection {
  /** address of the section that explains it: `folder/note#section` */
  id: string
  title: string
  /** the other notes that mention it */
  from: string[]
}

export interface Note {
  slug: string
  title: string
  tree: Root
}

const textOf = (nodes: (ElementContent | Root["children"][number])[]): string =>
  nodes
    .map((n) => (n.type === "text" ? n.value : n.type === "element" ? textOf(n.children) : ""))
    .join("")

const folderOf = (slug: string) => slug.split("/").slice(0, -1).join("/")

function findHeading(tree: Root, title: string): string | undefined {
  let id: string | undefined
  visit(tree, "element", (element: Element) => {
    if (!/^h[1-6]$/.test(element.tagName) || !element.properties.id) return
    // without the link icon at the end of the title
    const text = element.children.filter((c) => !(c.type === "element" && c.tagName === "a"))
    if (textOf(text).trim() === title) id ??= `${element.properties.id}`
  })
  return id
}

/** Topics whose section was not found, for example after a new title, go in `missing`. */
export function findSections(notes: Note[], topics: Topic[]) {
  const sections: GraphSection[] = []
  const missing: Topic[] = []
  const texts = new Map(notes.map((n) => [n.slug, textOf(n.tree.children)]))
  for (const topic of topics) {
    const home = notes.find((n) => n.title === topic.note)
    const heading = home && findHeading(home.tree, topic.section)
    if (!home || !heading) {
      missing.push(topic)
      continue
    }
    const words = [topic.name, ...(topic.also ?? [])].join("|")
    const mention = new RegExp(`\\b(${words})\\b`, "i")
    const from = notes
      .filter((n) => n !== home && folderOf(n.slug) === folderOf(home.slug))
      .filter((n) => !n.slug.endsWith("/index") && mention.test(texts.get(n.slug)!))
      .map((n) => n.slug)
    sections.push({ id: `${home.slug}#${heading}`, title: topic.name, from })
  }
  return { sections, missing }
}
