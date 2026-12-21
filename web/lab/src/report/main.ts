// Entry of the read-only HTML report (mxlpy.lab.report): draws the views
// inlined into the page as JSON, offline. Built into a single script and
// stylesheet (vite.report.config.ts) that the report inlines.
import "../app.css";
import "./font.css";
import { mount } from "svelte";
import type { ReportData } from "../lib/api.js";
import Report from "./Report.svelte";

// The report is light even in a dark OS: it is read and printed as a document
document.documentElement.style.colorScheme = "light";

const source = document.getElementById("report-data");
const target = document.getElementById("report");
if (source && target) {
  const data = JSON.parse(source.textContent ?? "null") as ReportData;
  mount(Report, { target, props: { data } });
}
