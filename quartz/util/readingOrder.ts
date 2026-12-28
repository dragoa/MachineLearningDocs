import { FullSlug, SimpleSlug, simplifySlug } from "./path"

export interface Note {
  slug?: FullSlug
  links?: SimpleSlug[]
  frontmatter?: { title?: string }
}

interface Entry {
  slug: string
  title: string
}

const folderOf = (slug: string) => slug.slice(0, slug.lastIndexOf("/") + 1)
const isFolderPage = (slug: string) => slug === "index" || slug.endsWith("/index")
const toEntry = (note: Note): Entry => ({
  slug: note.slug!,
  title: note.frontmatter?.title ?? note.slug!,
})

/**
 * The reading order is the one in which the home page links the notes, so it can
 * be changed by editing `content/index.md`. A folder takes the place of its first
 * linked note. What the home page does not link comes last, sorted by title.
 *
 * The sidebar runs a copy of this function in the browser: it must not use
 * anything from outside, nor contain named functions.
 */
function compare(homeLinks: string[], a: Entry, b: Entry): number {
  const [positionA, positionB] = [a, b].map(({ slug }) => {
    const i = slug.endsWith("/index")
      ? homeLinks.findIndex((link) => link.startsWith(slug.slice(0, -"index".length)))
      : homeLinks.indexOf(slug)
    return i === -1 ? homeLinks.length : i
  })
  return positionA - positionB || a.title.localeCompare(b.title, undefined, { numeric: true })
}

const homeLinksOf = (allNotes: Note[]): string[] => [
  ...new Set(allNotes.find((note) => note.slug === "index")?.links ?? []),
]

/** Previous and next note in the same folder. */
export function previousAndNext<T extends Note>(
  slug: FullSlug,
  allNotes: T[],
): { previous?: T; next?: T } {
  if (isFolderPage(slug)) return {}

  const homeLinks = homeLinksOf(allNotes)
  const notes = allNotes
    .filter((n) => n.slug && !isFolderPage(n.slug) && folderOf(n.slug) === folderOf(slug))
    .sort((a, b) => compare(homeLinks, toEntry(a), toEntry(b)))

  const current = notes.findIndex((note) => note.slug === slug)
  if (current === -1) return {}
  return { previous: notes[current - 1], next: notes[current + 1] }
}

let currentHomeLinks: string[] = []

/** Reads the order from the home page. Call it before rendering the pages. */
export function updateReadingOrder(allNotes: Note[]) {
  currentHomeLinks = homeLinksOf(allNotes).map((link) => simplifySlug(link as unknown as FullSlug))
}

/** `sort` option of the folder pages. */
export const sortFolderPage = (a: Note, b: Note) =>
  compare(currentHomeLinks, toEntry(a), toEntry(b))

/**
 * `sortFn` option of the sidebar. The sidebar is built in the browser from the
 * source code of this function, so the source must include the current order.
 */
export const sortSidebar = Object.assign(() => 0, {
  toString: () =>
    `(a, b) => (${compare.toString()})(${JSON.stringify(currentHomeLinks)}, ` +
    `{ slug: a.slug, title: a.displayName }, { slug: b.slug, title: b.displayName })`,
})
