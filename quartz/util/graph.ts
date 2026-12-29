/** Data and positions of the graph view. Drawing is in `graph.inline.ts`. */

import type { GraphSection } from "./graphSections"

export interface GraphNode {
  id: string
  title: string
  /** folder used for the colour, "" for the home page */
  group: string
  degree: number
  /** a section of a note, not a note */
  section?: boolean
}

export interface Graph {
  nodes: GraphNode[]
  links: [string, string][]
}

type ContentIndex = Record<string, { title: string; links?: string[] }>

const HOME = "index"
const isFolderPage = (id: string) => id.endsWith("/index")

/** `a/b/c/note` → `a/b`. Folders starting with "_" (like `_Extras`) count as one. */
export function groupOf(id: string): string {
  const folders = id.split("/").slice(0, -1)
  return folders.slice(0, folders[0]?.startsWith("_") ? 1 : 2).join("/")
}

/** Every note, the sections they link to and the links, in the order of the home page. */
export function buildGraph(index: ContentIndex, sections: GraphSection[] = []): Graph {
  const resolve = (link: string) => {
    if (link === "/" || link === "") return HOME
    return link.endsWith("/") ? link + "index" : link
  }

  const seen = new Set<string>()
  const links: Graph["links"] = []
  const degree = new Map<string, number>()
  for (const [source, { links: targets = [] }] of Object.entries(index)) {
    for (const target of targets.map(resolve)) {
      const key = [source, target].sort().join(" ")
      if (source === target || !index[target] || seen.has(key)) continue
      seen.add(key)
      links.push([source, target])
      degree.set(source, (degree.get(source) ?? 0) + 1)
      degree.set(target, (degree.get(target) ?? 0) + 1)
    }
  }

  const order = (index[HOME]?.links ?? []).map(resolve)
  const position = (id: string) => (order.includes(id) ? order.indexOf(id) : order.length)
  const nodes: GraphNode[] = Object.keys(index)
    // the automatic list of a folder says nothing here, unless a note links to it
    .filter((id) => !id.startsWith("tags/") && (degree.has(id) || !isFolderPage(id)))
    .sort((a, b) => position(a) - position(b))
    .map((id) => ({
      id,
      title: index[id].title,
      group: groupOf(id),
      degree: degree.get(id) ?? 0,
    }))

  for (const { id, title, from } of sections) {
    const linked = [id.split("#")[0], ...from].filter((note) => index[note])
    links.push(...linked.map((note): [string, string] => [note, id]))
    nodes.push({ id, title, group: groupOf(id), degree: linked.length, section: true })
  }
  return { nodes, links }
}

/** More dots than this do not fit in the small graph. */
const CROWDED = 12

/**
 * A note and the ones linked to it. The home page links everything, so it is left out.
 * With too many, only the topics explained in the note stay.
 */
export function neighbourhood({ nodes, links }: Graph, id: string): Graph {
  const near = new Set([id])
  for (const [a, b] of links) {
    if (a === id && b !== HOME) near.add(b)
    if (b === id && a !== HOME) near.add(a)
  }
  if (near.size > CROWDED) {
    for (const { id: other, section } of nodes) {
      if (section && !other.startsWith(`${id}#`)) near.delete(other)
    }
  }
  return {
    nodes: nodes.filter((n) => near.has(n.id)),
    links: links.filter(([a, b]) => near.has(a) && near.has(b)),
  }
}

export interface Heading {
  id: string
  /** 2 for h2, 3 for h3... */
  level: number
  text: string
}

/**
 * The topics being read, given the titles from the start of the note to the last one
 * passed. A topic counts in its own section, or under a title with its name. The
 * closest title wins: inside SFT, the part about LoRA is only LoRA.
 */
export function topicsAt(note: string, passed: Heading[], { nodes }: Graph): Set<string> {
  let level = Infinity
  for (const heading of [...passed].reverse()) {
    if (heading.level >= level) continue
    level = heading.level
    const words = ` ${heading.text.toLowerCase().replace(/[^a-z0-9]+/g, " ")} `
    const found = nodes.filter(
      ({ id, title, section }) =>
        section &&
        (id === `${note}#${heading.id}` ||
          words.includes(` ${title.toLowerCase().replace(/[^a-z0-9]+/g, " ")} `)),
    )
    if (found.length > 0) return new Set(found.map((n) => n.id))
  }
  return new Set()
}

/** Splits a title in short lines, with "…" when it does not fit. */
export function wrap(title: string, width: number, maxLines: number): string[] {
  const lines: string[] = []
  for (const word of title.split(/\s+/)) {
    const last = lines[lines.length - 1]
    if (last !== undefined && last.length + 1 + word.length <= width) {
      lines[lines.length - 1] = `${last} ${word}`
    } else {
      lines.push(word)
    }
  }
  if (lines.length > maxLines) {
    lines.length = maxLines
    lines[maxLines - 1] += "…"
  }
  return lines
}

/** A dot with its name below: the space it takes around the centre of the dot. */
export interface Body {
  x: number
  y: number
  half: number
  above: number
  below: number
  group: string
  fixed?: boolean
}

/**
 * Places the notes inside a `width` x `height` box: links attract, dots repel,
 * notes of the same folder stay together and names do not overlap.
 * No randomness: the same notes always give the same picture.
 */
export function place(
  bodies: Body[],
  links: [number, number][],
  width: number,
  height: number,
  byGroup: boolean,
) {
  const groups = [...new Set(bodies.filter((b) => !b.fixed).map((b) => b.group))]
  const anchors = new Map(
    groups.map((group, i) => {
      const angle = (2 * Math.PI * i) / groups.length - (3 * Math.PI) / 4
      return [
        group,
        { x: width * (0.5 + 0.3 * Math.cos(angle)), y: height * (0.5 + 0.3 * Math.sin(angle)) },
      ]
    }),
  )
  const centre = { x: width / 2, y: height / 2 }
  const free = bodies.filter((b) => !b.fixed)
  free.forEach((b, i) => {
    const from = byGroup ? anchors.get(b.group)! : centre
    const angle = byGroup ? i * 2.4 : (2 * Math.PI * i) / free.length - (3 * Math.PI) / 4
    const radius = byGroup ? 0.12 : 0.35
    b.x = from.x + width * radius * Math.cos(angle)
    b.y = from.y + height * radius * Math.sin(angle)
  })
  const spacing = Math.sqrt((width * height) / Math.max(bodies.length, 1))

  const steps = 300
  for (let step = 0; step < steps; step++) {
    const heat = 1 - step / steps // from free to move to still
    const move = (b: Body, dx: number, dy: number) => {
      if (b.fixed) return
      b.x += dx
      b.y += dy
    }

    for (const [i, j] of links) {
      const [a, b] = [bodies[i], bodies[j]]
      if (a.fixed || b.fixed) continue
      const [dx, dy] = [b.x - a.x, b.y - a.y]
      const distance = Math.hypot(dx, dy) || 1
      const pull = (heat * 0.04 * (distance - spacing)) / distance
      move(a, dx * pull, dy * pull)
      move(b, -dx * pull, -dy * pull)
    }

    for (const b of bodies) {
      const to = byGroup ? anchors.get(b.group) : centre
      const pull = heat * (byGroup ? 0.05 : 0.02)
      if (to) move(b, (to.x - b.x) * pull, (to.y - b.y) * pull)
    }

    for (let i = 0; i < bodies.length; i++) {
      for (let j = i + 1; j < bodies.length; j++) {
        const [a, b] = [bodies[i], bodies[j]]
        const [dx, dy] = [b.x - a.x || 0.01, b.y - a.y || 0.01]
        const squared = dx * dx + dy * dy
        const push = (heat * 0.12 * spacing * spacing) / Math.max(squared, 100)
        const distance = Math.sqrt(squared)
        move(a, (-dx / distance) * push, (-dy / distance) * push)
        move(b, (dx / distance) * push, (dy / distance) * push)
      }
    }

    // last: no overlaps, everything inside the box
    for (let i = 0; i < bodies.length; i++) {
      for (let j = i + 1; j < bodies.length; j++) {
        const [a, b] = [bodies[i], bodies[j]]
        const overlapX = a.half + b.half - Math.abs(b.x - a.x)
        const down = b.y > a.y
        const overlapY = down ? a.below + b.above - (b.y - a.y) : b.below + a.above - (a.y - b.y)
        if (overlapX <= 0 || overlapY <= 0) continue
        const share = a.fixed || b.fixed ? 1 : 0.5
        if (overlapX < overlapY) {
          const side = b.x > a.x ? 1 : -1
          move(a, -side * overlapX * share, 0)
          move(b, side * overlapX * share, 0)
        } else {
          const side = down ? 1 : -1
          move(a, 0, -side * overlapY * share)
          move(b, 0, side * overlapY * share)
        }
      }
    }
    for (const b of bodies) {
      if (b.fixed) continue
      b.x = Math.min(Math.max(b.x, b.half), Math.max(width - b.half, b.half))
      b.y = Math.min(Math.max(b.y, b.above), Math.max(height - b.below, b.above))
    }
  }

  // use the space that is left on each side of the centre
  const stretch = (free: number[]) => Math.min(Math.max(Math.min(...free), 1), 2)
  const left = stretch(bodies.map((b) => (centre.x - b.half) / Math.max(centre.x - b.x, 1)))
  const right = stretch(bodies.map((b) => (centre.x - b.half) / Math.max(b.x - centre.x, 1)))
  const up = stretch(bodies.map((b) => (centre.y - b.above) / Math.max(centre.y - b.y, 1)))
  const down = stretch(bodies.map((b) => (centre.y - b.below) / Math.max(b.y - centre.y, 1)))
  for (const b of bodies) {
    b.x = centre.x + (b.x - centre.x) * (b.x < centre.x ? left : right)
    b.y = centre.y + (b.y - centre.y) * (b.y < centre.y ? up : down)
  }
}
