import { QuartzComponentConstructor, QuartzComponentProps } from "./types"
import { resolveRelative } from "../util/path"
import { previousAndNext } from "../util/readingOrder"

/** Links to the previous and next note of the folder, at the end of each note. */
function PrevNext({ fileData, allFiles }: QuartzComponentProps) {
  const slug = fileData.slug!
  const { previous, next } = previousAndNext(slug, allFiles)
  if (!previous && !next) return null

  return (
    <nav class="prev-next" aria-label="Previous and next note">
      {previous && (
        <a class="previous" rel="prev" href={resolveRelative(slug, previous.slug!)}>
          <span>← Previous</span>
          {previous.frontmatter?.title}
        </a>
      )}
      {next && (
        <a class="next" rel="next" href={resolveRelative(slug, next.slug!)}>
          <span>Next →</span>
          {next.frontmatter?.title}
        </a>
      )}
    </nav>
  )
}

export default (() => PrevNext) satisfies QuartzComponentConstructor
