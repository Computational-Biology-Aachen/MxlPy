import { svelte, vitePreprocess } from "@sveltejs/vite-plugin-svelte";
import { defineConfig } from "vite";

// The read-only report entry (src/report): one script and one stylesheet
// that mxlpy.lab.report inlines into report.html, so it opens offline.
// Built after the lab (`npm run build`), whose adapter clears static/.

// Browsers with light-dark() (Baseline 2024-05): an older target makes
// lightningcss lower it to variables switched only by prefers-color-scheme,
// which ignores the color-scheme the theme toggle and the report set
const cssTarget = ["chrome123", "edge123", "firefox120", "safari17.5"];
export default defineConfig({
  plugins: [svelte({ preprocess: vitePreprocess() })],
  optimizeDeps: { exclude: ["@computational-biology-aachen/design"] },
  build: {
    outDir: "../../src/mxlpy/lab/static/report",
    emptyOutDir: true,
    copyPublicDir: false,
    cssCodeSplit: false,
    cssTarget,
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
