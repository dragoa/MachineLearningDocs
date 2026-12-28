import { QuartzComponent, QuartzComponentConstructor, QuartzComponentProps } from "./types"
import { classNames } from "../util/lang"
import style from "./styles/graph.scss"
// @ts-ignore
import script from "./scripts/graph.inline"

/** The notes linked to this one and, in a window, all the notes of the site. */
const Graph: QuartzComponent = ({ displayClass }: QuartzComponentProps) => (
  <div class={classNames(displayClass, "graph")}>
    <div class="graph-header">
      <h3>Graph View</h3>
      <button type="button" class="graph-open">
        All notes
      </button>
    </div>
    <div class="graph-near"></div>
    <dialog class="graph-dialog" aria-label="Graph of all the notes">
      <div class="graph-toolbar">
        <div class="graph-legend"></div>
        <button type="button" class="graph-close" aria-label="Close">
          ✕
        </button>
      </div>
      <div class="graph-all"></div>
    </dialog>
  </div>
)

Graph.css = style
Graph.afterDOMLoaded = script

export default (() => Graph) satisfies QuartzComponentConstructor
