import { QuartzComponent, QuartzComponentConstructor, QuartzComponentProps } from "./types"
import { classNames } from "../util/lang"
import style from "./styles/textSize.scss"
// @ts-ignore
import script from "./scripts/textSize.inline"

const Arrow = ({ path }: { path: string }) => (
  <svg viewBox="0 0 12 8" aria-hidden="true">
    <path d={path} />
  </svg>
)

/** Bigger or smaller text in the notes. The browser remembers the choice. */
const TextSize: QuartzComponent = ({ displayClass }: QuartzComponentProps) => (
  <div class={classNames(displayClass, "text-size")} role="group" aria-label="Text size">
    <button type="button" class="text-size-reset" aria-label="Normal text size">
      A
    </button>
    <div class="text-size-arrows">
      <button type="button" data-step="1" aria-label="Bigger text" title="Bigger text">
        <Arrow path="M2 6l4-4 4 4" />
      </button>
      <button type="button" data-step="-1" aria-label="Smaller text" title="Smaller text">
        <Arrow path="M2 2l4 4 4-4" />
      </button>
    </div>
  </div>
)

TextSize.css = style
TextSize.beforeDOMLoaded = script

export default (() => TextSize) satisfies QuartzComponentConstructor
