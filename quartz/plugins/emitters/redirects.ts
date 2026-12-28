import { redirects } from "../../redirects"
import { FullSlug, resolveRelative } from "../../util/path"
import { QuartzEmitterPlugin } from "../types"
import { write } from "./helpers"

const redirectPage = (url: string) => `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Page moved</title>
<link rel="canonical" href="${url}">
<meta name="robots" content="noindex">
<script>location.replace(${JSON.stringify(url)} + location.hash)</script>
<meta http-equiv="refresh" content="0; url=${url}">
</head>
<body>This page has moved: <a href="${url}">open it</a>.</body>
</html>
`

/** Writes a small page at each old address of `quartz/redirects.ts`. */
export const Redirects: QuartzEmitterPlugin = () => ({
  name: "Redirects",
  async *emit(ctx) {
    for (const [from, to] of Object.entries(redirects)) {
      const url = resolveRelative(from as FullSlug, to as FullSlug)
      yield write({ ctx, slug: from as FullSlug, ext: ".html", content: redirectPage(url) })
    }
  },
  async *partialEmit() {},
})
