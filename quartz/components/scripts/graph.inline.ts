import { getFullSlug, FullSlug, joinSegments, pathToRoot, resolveRelative } from "../../util/path"
import type { GraphSection } from "../../util/graphSections"
import { Body, buildGraph, Graph, neighbourhood, place, topicsAt, wrap } from "../../util/graph"

const COLOURS = 4 // --graph-1 ... --graph-4 in graph.scss, the other folders are grey
const READING_LINE = 120 // px from the top of the window, as in toc.inline.ts
const SVG = "http://www.w3.org/2000/svg"

function svg<K extends keyof SVGElementTagNameMap>(
  tag: K,
  attributes: Record<string, string | number>,
  ...children: (Element | string)[]
): SVGElementTagNameMap[K] {
  const element = document.createElementNS(SVG, tag)
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, `${value}`)
  element.append(...children)
  return element
}

function coloursOf({ nodes }: Graph): Map<string, string> {
  const colours = new Map([["", "var(--dark)"]])
  let used = 0
  for (const { group } of nodes) {
    if (colours.has(group)) continue
    const own = !group.startsWith("_") && used < COLOURS
    colours.set(group, own ? `var(--graph-${++used})` : "var(--graph-other)")
  }
  return colours
}

interface View {
  /** Fades everything but these notes; `null` shows them all again. */
  highlight(ids: Set<string> | null): void
  /** Marks the topics being read. */
  read(ids: Set<string>): void
  destroy(): void
}

/** `large`: the window with all the notes, which can be moved, zoomed and dragged. */
function draw(
  box: HTMLElement,
  graph: Graph,
  current: FullSlug,
  colours: Map<string, string>,
  large: boolean,
): View {
  const width = box.clientWidth
  const height = box.clientHeight
  const font = large ? 13 : 11
  const line = font * 1.2
  const crowded = graph.nodes.length > 12

  const notes = graph.nodes.map((node) => {
    const lines = wrap(node.title, large ? 24 : 16, 2)
    const radius = node.section
      ? 4
      : large
        ? 5 + Math.sqrt(node.degree) * 1.4
        : node.id === current
          ? 7
          : 5
    const half = (Math.max(...lines.map((l) => l.length)) * font * 0.49) / 2 + 4
    return { ...node, lines, radius, half, above: radius + 3, below: radius + lines.length * line }
  })
  const space = notes.reduce((sum, n) => sum + 2 * n.half * (n.above + n.below + 6), 0)
  const named = space < width * height * 0.75

  const centre = notes.findIndex((n) => n.id === (large ? "index" : current))
  const margin = large && named ? 6 : 0
  const bodies: Body[] = notes.map((n, i) => ({
    x: width / 2,
    y: height / 2,
    half: named ? n.half + margin : n.radius + 3,
    above: n.above + margin,
    below: named ? n.below + 6 + margin : n.radius + 3,
    group: n.group,
    fixed: i === centre,
  }))
  const at = new Map(notes.map((n, i) => [n.id, i]))
  const pairs = graph.links.map(([a, b]): [number, number] => [at.get(a)!, at.get(b)!])
  place(bodies, pairs, width, height, crowded)

  const linkElements = pairs.map(([a, b]) => {
    const home = large && (a === centre || b === centre)
    return svg("line", { class: home ? "graph-link home" : "graph-link" })
  })
  const nodeElements = notes.map((n) => {
    const url = new URL(resolveRelative(current, n.id as FullSlug), location.href)
    const name = svg("text", { "font-size": font })
    n.lines.forEach((text, i) => name.append(svg("tspan", { x: 0, dy: i ? line : 0 }, text)))
    return svg(
      "a",
      {
        href: url.href,
        class: `graph-node${n.id === current ? " current" : ""}${n.section ? " section" : ""}`,
        style: `--node: ${colours.get(n.group)}`,
      },
      svg("title", {}, n.section ? `${n.title} (section of a note)` : n.title),
      svg("circle", { class: "graph-target", r: Math.max(n.radius + 4, 12) }),
      svg("circle", { class: "graph-dot", r: n.radius }),
      name,
    )
  })
  const root = svg(
    "svg",
    { width, height, role: "group", "aria-label": "Linked notes" },
    svg("g", {}, ...linkElements),
    svg("g", {}, ...nodeElements),
  )
  box.replaceChildren(root)

  let view = { x: 0, y: 0, zoom: 1 }
  let active: Set<string> | null = null
  let reading = new Set<string>()
  let hovered = -1

  const paint = () => {
    const x = (i: number) => bodies[i].x * view.zoom + view.x
    const y = (i: number) => bodies[i].y * view.zoom + view.y
    pairs.forEach(([a, b], i) => {
      const element = linkElements[i]
      element.setAttribute("x1", `${x(a)}`)
      element.setAttribute("y1", `${y(a)}`)
      element.setAttribute("x2", `${x(b)}`)
      element.setAttribute("y2", `${y(b)}`)
      const [idA, idB] = [notes[a].id, notes[b].id]
      const on = hovered >= 0 ? a === hovered || b === hovered : active?.has(idA) && active.has(idB)
      element.classList.toggle("on", active !== null && !!on)
      element.classList.toggle("off", active !== null && !on)
    })

    // names keep their size when zooming, so show the ones that have room
    const shown: { x: number; y: number; half: number; height: number }[] = []
    const priority = notes
      .map((n, i) => ({
        i,
        first:
          i === hovered ? 3 : n.id === current || reading.has(n.id) ? 2 : active?.has(n.id) ? 1 : 0,
      }))
      .sort((a, b) => b.first - a.first || notes[b.i].degree - notes[a.i].degree)
    for (const { i } of priority) {
      const n = notes[i]
      const element = nodeElements[i]
      element.setAttribute("transform", `translate(${x(i)} ${y(i)})`)
      element.classList.toggle("off", active !== null && !active.has(n.id))
      element.classList.toggle("reading", reading.has(n.id))

      const tall = n.lines.length * line
      // keep the name inside the box
      const shift = Math.min(Math.max(x(i), n.half), width - n.half) - x(i)
      const under = y(i) + n.radius + tall + 4 <= height || y(i) > height
      const top = under ? n.radius + 2 : -n.radius - 4 - tall
      const place = { x: x(i) + shift, y: y(i) + top, half: n.half - 3, height: tall }
      const free =
        shown.every(
          (s) =>
            Math.abs(s.x - place.x) >= s.half + place.half ||
            s.y >= place.y + place.height ||
            place.y >= s.y + s.height,
        ) &&
        notes.every(
          ({ radius }, j) =>
            j === i ||
            Math.abs(x(j) - place.x) >= place.half + radius ||
            y(j) + radius <= place.y ||
            y(j) - radius >= place.y + place.height,
        )
      const visible = i === hovered || ((named || large) && free)
      if (visible) shown.push(place)
      const name = element.lastElementChild as SVGTextElement
      name.style.display = visible ? "" : "none"
      name.setAttribute("transform", `translate(${shift} ${top + font * 0.9})`)
    }
  }

  const highlight = (ids: Set<string> | null) => {
    active = ids
    paint()
  }
  const read = (ids: Set<string>) => {
    reading = ids
    paint()
  }
  const hover = (i: number) => {
    hovered = i
    if (i < 0) return highlight(null)
    const linked = pairs.filter((pair) => pair.includes(i)).flat()
    highlight(new Set([i, ...linked].map((j) => notes[j].id)))
  }

  let dragged = -1
  let moved = false
  let start = { x: 0, y: 0, viewX: 0, viewY: 0 }
  let pointer: number | undefined

  nodeElements.forEach((element, i) => {
    element.addEventListener("pointerenter", () => pointer === undefined && hover(i))
    element.addEventListener("pointerleave", () => pointer === undefined && hover(-1))
    element.addEventListener("focus", () => element.matches(":focus-visible") && hover(i))
    element.addEventListener("blur", () => hover(-1))
    element.addEventListener("dragstart", (event) => event.preventDefault())
    element.addEventListener("click", (event) => {
      if (event.ctrlKey || event.metaKey || event.shiftKey) return
      event.preventDefault()
      if (moved) return
      box.closest("dialog")?.close()
      window.spaNavigate(new URL(element.href.baseVal))
    })
  })

  if (large) {
    root.addEventListener("pointerdown", (event) => {
      if (event.button !== 0) return
      const node = (event.target as Element).closest<SVGAElement>(".graph-node")
      dragged = node ? nodeElements.indexOf(node) : -1
      pointer = event.pointerId
      moved = false
      start = { x: event.clientX, y: event.clientY, viewX: view.x, viewY: view.y }
    })
    root.addEventListener("pointermove", (event) => {
      if (event.pointerId !== pointer) return
      const [dx, dy] = [event.clientX - start.x, event.clientY - start.y]
      if (!moved) {
        if (Math.hypot(dx, dy) < 4) return
        moved = true
        root.setPointerCapture(pointer)
      }
      if (dragged < 0) {
        view = { ...view, x: start.viewX + dx, y: start.viewY + dy }
        return paint()
      }
      const corner = root.getBoundingClientRect()
      const body = bodies[dragged]
      body.x = (event.clientX - corner.left - view.x) / view.zoom
      body.y = (event.clientY - corner.top - view.y) / view.zoom
      paint()
    })
    const release = (event: PointerEvent) => {
      if (event.pointerId !== pointer) return
      pointer = undefined
      dragged = -1
      if (moved) hover(-1)
    }
    root.addEventListener("pointerup", release)
    root.addEventListener("pointercancel", release)
    root.addEventListener(
      "wheel",
      (event) => {
        event.preventDefault()
        const corner = root.getBoundingClientRect()
        const [px, py] = [event.clientX - corner.left, event.clientY - corner.top]
        const zoom = Math.min(Math.max(view.zoom * Math.exp(-event.deltaY * 0.002), 0.5), 5)
        const ratio = zoom / view.zoom
        view = { zoom, x: px - (px - view.x) * ratio, y: py - (py - view.y) * ratio }
        paint()
      },
      { passive: false },
    )
  }

  paint()
  return { highlight, read, destroy: () => box.replaceChildren() }
}

async function fetchSections(current: FullSlug): Promise<GraphSection[]> {
  const url = joinSegments(pathToRoot(current), "static/graphSections.json")
  const response = await fetch(url).catch(() => undefined)
  return response?.ok ? response.json() : []
}

/** Draws now and again when the size of the box changes. */
function drawAndResize(box: HTMLElement, make: () => View) {
  let view: View | undefined
  let size = ""
  let reading = new Set<string>()
  const observer = new ResizeObserver(() => {
    const next = `${box.clientWidth}x${box.clientHeight}`
    if (next === size || !box.clientWidth || !box.clientHeight) return
    size = next
    view?.destroy()
    view = make()
    view.read(reading)
  })
  observer.observe(box)
  return {
    highlight: (ids: Set<string> | null) => view?.highlight(ids),
    read: (ids: Set<string>) => {
      reading = ids
      view?.read(ids)
    },
    destroy: () => {
      observer.disconnect()
      view?.destroy()
    },
  }
}

/** Calls `show` with the topics being read, now and when they change. */
function followReading(note: FullSlug, graph: Graph, show: (ids: Set<string>) => void) {
  const headings = [
    ...document.querySelectorAll<HTMLElement>(".center article :is(h2, h3, h4)[id]"),
  ]
  const titles = headings.map((h) => ({
    id: h.id,
    level: Number(h.tagName[1]),
    text: h.textContent ?? "",
  }))
  let last = ""
  let frame = 0
  const update = () => {
    frame = 0
    const next = headings.findIndex((h) => h.getBoundingClientRect().top > READING_LINE)
    const topics = topicsAt(note, next < 0 ? titles : titles.slice(0, next), graph)
    const key = [...topics].join(" ")
    if (key === last) return
    last = key
    show(topics)
  }
  const onScroll = () => {
    if (!frame) frame = requestAnimationFrame(update)
  }
  update()
  window.addEventListener("scroll", onScroll, { passive: true })
  window.addEventListener("resize", onScroll)
  return () => {
    cancelAnimationFrame(frame)
    window.removeEventListener("scroll", onScroll)
    window.removeEventListener("resize", onScroll)
  }
}

async function setupGraph() {
  const roots = [...document.querySelectorAll<HTMLElement>(".graph")]
  if (roots.length === 0) return

  let cancelled = false
  const cleanups: (() => void)[] = []
  window.addCleanup(() => {
    cancelled = true
    cleanups.forEach((cleanup) => cleanup())
  })

  const current = getFullSlug(window)
  const [index, sections] = await Promise.all([fetchData, fetchSections(current)])
  if (cancelled) return
  const graph = buildGraph(index, sections)
  const colours = coloursOf(graph)

  for (const root of roots) {
    const near = root.querySelector<HTMLElement>(".graph-near")!
    const all = root.querySelector<HTMLElement>(".graph-all")!
    const legend = root.querySelector<HTMLElement>(".graph-legend")!
    const dialog = root.querySelector<HTMLDialogElement>(".graph-dialog")!
    const open = root.querySelector<HTMLElement>(".graph-open")!
    const close = root.querySelector<HTMLElement>(".graph-close")!

    const linked = current === "index" ? graph : neighbourhood(graph, current)
    const small = drawAndResize(near, () => draw(near, linked, current, colours, false))
    const big = drawAndResize(all, () => draw(all, graph, current, colours, true))

    const stopReading = followReading(current, graph, (topics) => {
      small.read(topics)
      big.read(topics)
    })

    // folder names: point at one to see its notes, click to keep them
    let kept: string | undefined
    const showFolder = (folder?: string) =>
      big.highlight(
        folder === undefined
          ? null
          : new Set(graph.nodes.filter((n) => n.group === folder).map((n) => n.id)),
      )
    const folders = [...colours.keys()].filter((folder) => folder !== "")
    const buttons = folders.map((folder) => {
      const button = document.createElement("button")
      button.type = "button"
      button.style.setProperty("--node", colours.get(folder)!)
      button.textContent = (index[`${folder}/index` as FullSlug]?.title ?? folder).replace(/^_/, "")
      button.setAttribute("aria-pressed", "false")
      button.addEventListener("pointerenter", () => showFolder(folder))
      button.addEventListener("pointerleave", () => showFolder(kept))
      button.addEventListener("click", () => {
        kept = kept === folder ? undefined : folder
        buttons.forEach((b, i) => b.setAttribute("aria-pressed", `${folders[i] === kept}`))
        showFolder(kept)
      })
      return button
    })
    legend.replaceChildren(...buttons)

    const toggle = () => (dialog.open ? dialog.close() : dialog.showModal())
    const closeIt = () => dialog.close()
    const onBackdrop = (event: MouseEvent) => event.target === dialog && dialog.close()
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== "g" || !(event.ctrlKey || event.metaKey) || event.shiftKey) return
      event.preventDefault()
      toggle()
    }
    open.addEventListener("click", toggle)
    close.addEventListener("click", closeIt)
    dialog.addEventListener("click", onBackdrop)
    document.addEventListener("keydown", onKey)
    cleanups.push(() => {
      stopReading()
      small.destroy()
      big.destroy()
      dialog.close()
      open.removeEventListener("click", toggle)
      close.removeEventListener("click", closeIt)
      dialog.removeEventListener("click", onBackdrop)
      document.removeEventListener("keydown", onKey)
    })
  }
}

document.addEventListener("nav", setupGraph)
