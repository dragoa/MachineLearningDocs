// Table of contents: highlight only the section being read, and land on the
// right heading when a page is opened from a link with a #hash.
const READING_LINE = 120 // px from the top of the window

function setupToc() {
  const links = [...document.querySelectorAll<HTMLAnchorElement>(".toc-content a[data-for]")]
  const sections = links
    .map((link) => ({ link, heading: document.getElementById(link.dataset.for!) }))
    .filter((s): s is { link: HTMLAnchorElement; heading: HTMLElement } => s.heading !== null)

  let current: HTMLAnchorElement | undefined
  let frame = 0

  const update = () => {
    frame = 0
    let next = sections[0]?.link
    for (const { link, heading } of sections) {
      if (heading.getBoundingClientRect().top > READING_LINE) break
      next = link
    }
    // the last section may be too short to ever reach the reading line
    const page = document.documentElement
    if (window.scrollY > 0 && window.scrollY + window.innerHeight >= page.scrollHeight - 2) {
      next = sections[sections.length - 1]?.link
    }
    if (next === current) return

    current?.classList.remove("current")
    current?.removeAttribute("aria-current")
    next?.classList.add("current")
    next?.setAttribute("aria-current", "true")
    current = next

    showCurrent()
  }

  // keep the current entry visible when the list itself scrolls
  const showCurrent = () => {
    const list = current?.closest<HTMLElement>(".toc-content")
    if (!current || !list) return
    const offset = current.getBoundingClientRect().top - list.getBoundingClientRect().top
    list.scrollTop += offset - list.clientHeight / 2
  }

  const onScroll = () => {
    if (!frame) frame = requestAnimationFrame(update)
  }

  update()
  window.addEventListener("scroll", onScroll, { passive: true })
  window.addEventListener("resize", onScroll)

  // the list goes back to the top while it is closed
  const header = document.querySelector(".toc-header")
  const onToggle = () => requestAnimationFrame(showCurrent)
  header?.addEventListener("click", onToggle)

  // Images have no size until they load, so the first jump to a #hash stops
  // too early. Jump again once they are ready, unless the reader has moved.
  let cancelled = false
  const cancel = () => (cancelled = true)
  const userEvents = ["wheel", "touchstart", "keydown", "mousedown"]
  const target = location.hash
    ? document.getElementById(decodeURIComponent(location.hash.slice(1)))
    : null
  if (target) {
    userEvents.forEach((e) => window.addEventListener(e, cancel, { passive: true, once: true }))
    const images = [...document.querySelectorAll<HTMLImageElement>("article img")]
    const loaded = images.map((img) =>
      img.complete
        ? Promise.resolve()
        : new Promise<void>((done) => {
            img.addEventListener("load", () => done(), { once: true })
            img.addEventListener("error", () => done(), { once: true })
          }),
    )
    Promise.all([...loaded, document.fonts.ready]).then(() =>
      requestAnimationFrame(() => {
        if (!cancelled) target.scrollIntoView({ behavior: "instant" })
      }),
    )
  }

  window.addCleanup(() => {
    cancelled = true
    cancelAnimationFrame(frame)
    window.removeEventListener("scroll", onScroll)
    window.removeEventListener("resize", onScroll)
    header?.removeEventListener("click", onToggle)
    userEvents.forEach((e) => window.removeEventListener(e, cancel))
  })
}

document.addEventListener("nav", setupToc)
