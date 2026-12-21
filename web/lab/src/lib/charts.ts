// Chart specs of mxlpy.lab.views → props of the design system's charts.

import type {
  PlotMarker,
  PlotRule,
  PlotSeries,
} from "@computational-biology-aachen/design/PlotChart.svelte";
import type { ChartSpec, Series } from "./api.js";

/**
 * RWTH palette as design tokens, starting with the design's chart colours
 * --color-c1..c4 (petrol, violet, blue, magenta); index 7 is neutral (e.g.
 * parameters that stay fixed) and the same in both schemes. The tokens are
 * light-dark() pairs (darker RWTH colours on light backgrounds, lighter
 * variants on dark ones); canvas can't read them, so `chartPalette`
 * (palette.svelte.ts) resolves them to rgb() at the chart.
 */
export const PALETTE_TOKENS = [
  "var(--rwth-petrol)",
  "var(--rwth-violet)",
  "var(--rwth-blue)",
  "var(--rwth-magenta)",
  "var(--rwth-orange)",
  "var(--rwth-green)",
  "var(--rwth-bordeaux)",
  "rgb(148, 163, 184)",
  "var(--rwth-turquoise)",
  "var(--rwth-lilac)",
];

/** The light values of `PALETTE_TOKENS`: the palette outside a page. */
export const PALETTE = [
  "rgb(0, 97, 101)",
  "rgb(97, 33, 88)",
  "rgb(0, 84, 159)",
  "rgb(227, 0, 102)",
  "rgb(246, 168, 0)",
  "rgb(87, 171, 39)",
  "rgb(161, 16, 53)",
  "rgb(148, 163, 184)",
  "rgb(0, 152, 161)",
  "rgb(122, 111, 172)",
];

export function color(i: number, palette: string[] = PALETTE): string {
  return palette[((i % palette.length) + palette.length) % palette.length];
}

/**
 * Sequential colours (viridis) of scatter points by value, low to high, as
 * light-dark() pairs: no single viridis ramp is readable on both schemes
 * (its dark end vanishes on the dark background, its yellow end on the light
 * one). Light: viridis 0–0.5, dark: 0.4–1, each >= 3:1 against design's
 * --color-bg and --color-surface. Resolved to rgb() by `sequentialPalette`
 * (palette.svelte.ts).
 */
export const SEQUENTIAL_TOKENS = [
  "light-dark(rgb(68, 1, 84), rgb(42, 120, 142))",
  "light-dark(rgb(72, 36, 117), rgb(31, 149, 139))",
  "light-dark(rgb(65, 68, 135), rgb(44, 177, 126))",
  "light-dark(rgb(53, 95, 141), rgb(99, 203, 95))",
  "light-dark(rgb(42, 120, 142), rgb(176, 221, 47))",
  "light-dark(rgb(33, 145, 140), rgb(253, 231, 37))",
];

/** The light values of `SEQUENTIAL_TOKENS`: the ramp outside a page. */
export const SEQUENTIAL = [
  "rgb(68, 1, 84)",
  "rgb(72, 36, 117)",
  "rgb(65, 68, 135)",
  "rgb(53, 95, 141)",
  "rgb(42, 120, 142)",
  "rgb(33, 145, 140)",
];

type Point = [number, number, number?, number?];

function finitePoints(s: Series): Point[] {
  const out: Point[] = [];
  s.x.forEach((x, i) => {
    const y = s.y[i];
    if (typeof x !== "number" || y === null || !Number.isFinite(y)) return;
    if (s.type === "band") {
      const lo = s.lower?.[i];
      const hi = s.upper?.[i];
      if (lo === null || lo === undefined || hi === null || hi === undefined)
        return;
      out.push([x, y, lo, hi]);
    } else if (s.type === "scatter") {
      const v = s.value?.[i];
      if (v === null || v === undefined || !Number.isFinite(v)) return;
      out.push([x, y, v]);
    } else {
      out.push([x, y]);
    }
  });
  // A path keeps its order (outlines go back and forth in x)
  return s.type === "path" ? out : out.sort((a, b) => a[0] - b[0]);
}

function fmt(v: number): string {
  return Number.isInteger(v) ? String(v) : v.toPrecision(2);
}

/** Scatter points split into one series per colour level of their value. */
export function scatterLevels(
  s: Series,
  sequential: string[] = SEQUENTIAL,
): PlotSeries[] {
  const pts = finitePoints(s);
  if (pts.length === 0) return [];
  const values = pts.map((p) => p[2] as number);
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  const n = hi > lo ? sequential.length : 1;
  const levels: Point[][] = Array.from({ length: n }, () => []);
  for (const p of pts) {
    const k =
      n === 1
        ? 0
        : Math.min(
            Math.floor(((p[2] as number) - lo) / ((hi - lo) / n)),
            n - 1,
          );
    levels[k].push(p);
  }
  const step = (hi - lo) / n;
  return levels.flatMap((level, k) =>
    level.length === 0
      ? []
      : [
          {
            label:
              n === 1
                ? `${s.label} ${fmt(lo)}`
                : `${s.label} ${fmt(lo + k * step)}–${fmt(lo + (k + 1) * step)}`,
            x: level.map((p) => p[0]),
            y: level.map((p) => p[1]),
            style: "markers" as const,
            marker: "o" as const,
            markerSize: 3,
            color: sequential[n === 1 ? 0 : k],
            zorder: 1,
          },
        ],
  );
}

/** A density histogram (bin edges `x`, heights `y`) as a filled step line. */
export function histogramSeries(
  s: Series,
  palette: string[] = PALETTE,
): PlotSeries | null {
  const edges = s.x.filter((x): x is number => typeof x === "number");
  if (edges.length < 2 || s.y.length !== edges.length - 1) return null;
  const x: number[] = [];
  const y: number[] = [];
  s.y.forEach((h, i) => {
    const v = h ?? 0;
    x.push(edges[i], edges[i + 1]);
    y.push(v, v);
  });
  const c = color(s.color, palette);
  return {
    label: s.label,
    x,
    y,
    fillTo: y.map(() => 0),
    color: c,
    alpha: 0.6,
    lineWidth: 1,
    zorder: 0,
  };
}

/** Log axes only help (and get tick labels) over at least a decade. */
function spansDecade(values: number[]): boolean {
  if (values.length === 0 || values.some((v) => !(v > 0))) return false;
  return Math.max(...values) / Math.min(...values) >= 10;
}

/**
 * Relative spread below which the lab draws an axis as flat: objectives that
 * differ in the seventh digit are the same fit, and an axis over such a range
 * (live traces of refits that start at the optimum span ~1e-14) has no
 * readable ticks. Stricter than PlotChart's own guard (1e-9).
 */
const FLAT = 1e-6;

/** Limits around the value of flat data (± 5 %), undefined otherwise. */
export function flatLimits(values: number[]): [number, number] | undefined {
  let lo = Infinity;
  let hi = -Infinity;
  for (const v of values) {
    if (!Number.isFinite(v)) continue;
    lo = Math.min(lo, v);
    hi = Math.max(hi, v);
  }
  if (!Number.isFinite(lo)) return undefined;
  const size = Math.max(Math.abs(lo), Math.abs(hi));
  if (hi - lo > FLAT * size) return undefined;
  const mid = (lo + hi) / 2;
  const pad = size > 0 ? 0.05 * size : 1;
  return [mid - pad, mid + pad];
}

export interface XYProps {
  series: PlotSeries[];
  xLabel: string;
  yLabel: string;
  logX: boolean;
  logY: boolean;
  /** Fixed limits of flat data (see `flatLimits`) */
  xLim?: [number, number];
  yLim?: [number, number];
  hLines: PlotRule[];
  legend: boolean;
}

export function xyProps(
  spec: ChartSpec,
  palette: string[] = PALETTE,
  sequential: string[] = SEQUENTIAL,
): XYProps {
  const series: PlotSeries[] = [];
  const labelled = new Set<string>();
  for (const s of spec.series) {
    if (s.type === "scatter") {
      for (const level of scatterLevels(s, sequential)) {
        labelled.add(level.label as string);
        series.push(level);
      }
      continue;
    }
    if (s.type === "hist") {
      const hist = histogramSeries(s, palette);
      if (hist) series.push({ ...hist, label: undefined });
      continue;
    }
    const pts = finitePoints(s);
    if (pts.length === 0) continue;
    const c = color(s.color, palette);
    // One legend entry per label (data and prediction share a colour)
    const label = labelled.has(s.label) ? undefined : s.label;
    labelled.add(s.label);
    if (s.type === "band") {
      series.push({
        label: `${s.label} (interval)`,
        x: pts.map((p) => p[0]),
        y: pts.map((p) => p[3] as number),
        fillTo: pts.map((p) => p[2] as number),
        color: c,
        alpha: 0.25,
        lineWidth: 0,
        zorder: 0,
      });
      series.push({
        label,
        x: pts.map((p) => p[0]),
        y: pts.map((p) => p[1]),
        color: c,
        zorder: 1,
      });
    } else if (s.type === "points") {
      const marked = s.marker !== undefined;
      series.push({
        label,
        x: pts.map((p) => p[0]),
        y: pts.map((p) => p[1]),
        style: "markers",
        marker: (s.marker ?? "o") as PlotMarker,
        markerSize: marked ? 5 : 3,
        ...(s.hollow ? { markerFace: "none", markerEdge: c } : {}),
        color: c,
        alpha: marked ? 1 : 0.7,
        zorder: marked ? 3 : 2,
      });
    } else {
      series.push({
        label,
        x: pts.map((p) => p[0]),
        y: pts.map((p) => p[1]),
        color: c,
        dash: s.dashed ? "dashed" : "solid",
        zorder: 1,
      });
    }
  }
  const xs = series.flatMap((s) => s.x);
  const ys = [
    ...series.flatMap((s) => [...s.y, ...(s.fillTo ?? [])]),
    ...spec.hlines.map((h) => h.y),
  ];
  const xLim = flatLimits(xs);
  const yLim = flatLimits(ys);
  const logX = spec.x.log && !xLim && spansDecade(xs);
  const logY = spec.y.log && !yLim && spansDecade(series.flatMap((s) => s.y));
  return {
    series,
    xLabel: spec.x.label,
    yLabel: spec.y.label,
    logX,
    logY,
    xLim,
    yLim,
    hLines: spec.hlines.map((h) => ({
      value: h.y,
      color: "rgb(100 116 139)",
      dash: "dashed",
    })),
    legend: labelled.size > 1,
  };
}

export interface BarProps {
  categories: string[];
  stacks: { label: string; values: number[]; color: string }[];
  yLabel: string;
}

export function barProps(
  spec: ChartSpec,
  palette: string[] = PALETTE,
): BarProps {
  const categories: string[] = [];
  for (const s of spec.series) {
    for (const x of s.x) {
      const key = String(x);
      if (!categories.includes(key)) categories.push(key);
    }
  }
  const stacks = spec.series.map((s) => {
    const values = categories.map((cat) => {
      const i = s.x.findIndex((x) => String(x) === cat);
      return i < 0 ? 0 : (s.y[i] ?? 0);
    });
    return { label: s.label, values, color: color(s.color, palette) };
  });
  return { categories, stacks, yLabel: spec.y.label };
}

/** Loss traces of a running step as a chart spec (best objective over time). */
export function traceChart(
  traces: Record<string, [number, number][]>,
): ChartSpec {
  const series: Series[] = Object.entries(traces).map(([group, t], i) => ({
    label: group,
    type: "line",
    x: t.map((p) => p[0]),
    y: t.map((p) => p[1]),
    color: i,
    dashed: false,
  }));
  const positive = series.every((s) => s.y.every((v) => v === null || v > 0));
  return {
    id: "trace",
    title: "Best objective",
    kind: "xy",
    x: { label: "seconds", log: false },
    y: { label: "objective", log: positive },
    series,
    hlines: [],
  };
}

/** Sorted final objectives of the finished starts of every fit group. */
export function waterfallChart(
  waterfalls: Record<string, number[]>,
): ChartSpec {
  const series: Series[] = Object.entries(waterfalls)
    .filter(([, v]) => v.length > 0)
    .map(([group, v], i) => ({
      label: group,
      type: "points",
      x: v.map((_, j) => j + 1),
      y: v,
      color: i,
      dashed: false,
    }));
  const positive = series.every((s) => s.y.every((v) => v === null || v > 0));
  return {
    id: "waterfall",
    title: "Finished starts",
    kind: "xy",
    x: { label: "start (sorted)", log: false },
    y: { label: "objective", log: positive },
    series,
    hlines: [],
  };
}
