import { svelte, vitePreprocess } from "@sveltejs/vite-plugin-svelte";
import { defineConfig } from "vite";

// The read-only report entry (src/report): one script and one stylesheet
// that mxlpy.lab.report inlines into report.html, so it opens offline.
// Built after the lab (`npm run build`), whose adapter clears static/.
export default defineConfig({
  plugins: [svelte({ preprocess: vitePreprocess() })],
  optimizeDeps: { exclude: ["@computational-biology-aachen/design"] },
  build: {
    outDir: "../../src/mxlpy/lab/static/report",
    emptyOutDir: true,
    copyPublicDir: false,
    cssCodeSplit: false,
    assetsInlineLimit: Number.MAX_SAFE_INTEGER,
    lib: {
      entry: "src/report/main.ts",
      formats: ["iife"],
      name: "mxlpyLabReport",
      fileName: () => "report.js",
      cssFileName: "report",
    },
  },
});
