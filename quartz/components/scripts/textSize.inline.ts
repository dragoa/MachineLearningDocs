// Text size of the notes. It runs before the page is drawn, so that a saved
// size is there from the start. The style is in styles/textSize.scss.
import { changeSize, DEFAULT_SIZE, MAX_SIZE, MIN_SIZE, readSize } from "../../util/textSize"

const KEY = "text-size"
const READING_LINE = 120 // px from the top of the window

let size = readSize(localStorage.getItem(KEY))

const applySize = () =>
  document.documentElement.style.setProperty("--text-size", String(size / DEFAULT_SIZE))

applySize()

/** The paragraph, row or title being read, to keep it still while the text changes. */
function findReading(): Element | undefined {
  if (window.scrollY === 0) return undefined
  const blocks = document.querySelectorAll(
    ".center article :is(p, li, tr, pre, h1, h2, h3, h4, img)",
  )
  return [...blocks].find((block) => block.getBoundingClientRect().bottom > READING_LINE)
}

function setupTextSize() {
  const controls = [...document.querySelectorAll<HTMLElement>(".text-size")]

  const update = () => {
    for (const control of controls) {
      const reset = control.querySelector<HTMLButtonElement>(".text-size-reset")!
      reset.title = size === DEFAULT_SIZE ? "Text size" : `Text size: ${size}%. Click to reset`
      for (const arrow of control.querySelectorAll<HTMLButtonElement>("[data-step]")) {
        const limit = arrow.dataset.step === "1" ? MAX_SIZE : MIN_SIZE
        // not "disabled", which would lose the keyboard focus
        arrow.setAttribute("aria-disabled", String(size === limit))
      }
    }
  }

  const onClick = (event: MouseEvent) => {
    const button = (event.target as Element).closest("button")
    if (!button) return
    const step = button.dataset.step
    const reading = findReading()
    const before = reading?.getBoundingClientRect().top ?? 0

    size = step ? changeSize(size, Number(step)) : DEFAULT_SIZE
    localStorage.setItem(KEY, String(size))
    applySize()
    update()

    if (reading) {
      const moved = reading.getBoundingClientRect().top - before
      window.scrollBy({ top: moved, behavior: "instant" })
    }
  }

  update()
  for (const control of controls) {
    control.addEventListener("click", onClick)
    window.addCleanup(() => control.removeEventListener("click", onClick))
  }
}

document.addEventListener("nav", setupTextSize)
