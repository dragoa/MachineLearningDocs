import { Root } from "hast"
import { topics } from "../../graphTopics"
import { FullSlug } from "../../util/path"
import { findSections } from "../../util/graphSections"
import { QuartzEmitterPlugin } from "../types"
import { write } from "./helpers"

/** Writes the topics shown in the graph view (quartz/components/Graph.tsx). */
export const GraphSections: QuartzEmitterPlugin = () => ({
  name: "GraphSections",
  async *emit(ctx, content) {
    const notes = content.map(([tree, { data }]) => ({
      slug: data.slug!,
      title: data.frontmatter?.title ?? "",
      tree: tree as Root,
    }))
    const { sections, missing } = findSections(notes, topics)
    for (const { name, note, section } of missing) {
      console.warn(`Graph topic "${name}": no section "${section}" in "${note}"`)
    }
    yield write({
      ctx,
      slug: "static/graphSections" as FullSlug,
      ext: ".json",
      content: JSON.stringify(sections),
    })
  },
})
