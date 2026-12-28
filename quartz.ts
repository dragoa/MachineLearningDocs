import Graph from "./quartz/components/Graph"
import TextSize from "./quartz/components/TextSize"
import { componentRegistry } from "./quartz/components/registry"
import {
  loadQuartzConfig,
  loadQuartzLayout,
  ownEntries,
} from "./quartz/plugins/loader/config-loader"
import { sortFolderPage, sortSidebar } from "./quartz/util/readingOrder"

// Folder pages and sidebar follow the order of the links in content/index.md
componentRegistry.setOptionOverrides("@quartz-community/folder-page", { sort: sortFolderPage })
componentRegistry.setOptionOverrides("@quartz-community/explorer", { sortFn: sortSidebar })

// Our own text size control, in the toolbar between search and dark mode
componentRegistry.register("text-size", TextSize, "text-size")
ownEntries.push({
  source: "text-size",
  enabled: true,
  layout: { position: "left", priority: 28, display: "all", group: "toolbar" },
})

// Our own graph view (quartz/components/Graph.tsx) in place of the plugin's one:
// before loading the plugins, to be the one in the pages, and after, so that the
// script of the plugin is not added to the site
const graphPlugin = "@quartz-community/graph"
componentRegistry.register(graphPlugin, Graph, graphPlugin)
const config = await loadQuartzConfig()
for (const name of ["Graph", `${graphPlugin}/Graph`]) {
  componentRegistry.register(name, Graph, graphPlugin)
}

export default config
export const layout = await loadQuartzLayout()
