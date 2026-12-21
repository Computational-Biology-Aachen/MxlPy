import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { describe, expect, it } from "vitest";
import type { ChartSpec } from "../../src/lib/api.js";
import {
  barProps,
  color,
  flatLimits,
  histogramSeries,
  PALETTE,
  PALETTE_TOKENS,
  scatterLevels,
  SEQUENTIAL,
  SEQUENTIAL_TOKENS,
  traceChart,
  waterfallChart,
  xyProps,
} from "../../src/lib/charts.js";

const base: Omit<ChartSpec, "series"> = {
  id: "c",
  title: "c",
  kind: "xy",
  x: { label: "time", log: false },
  y: { label: "value", log: true },
  hlines: [{ y: 1.9, label: "threshold" }],
};

describe("xyProps", () => {
  it("draws data as markers and predictions as lines, one legend entry each", () => {
    const props = xyProps({
      ...base,
      series: [
        {
          label: "x",
          type: "points",
          x: [2, 1, 3],
          y: [0.5, null, 0.2],
          color: 0,
          dashed: false,
        },
        {
          label: "x",
          type: "line",
          x: [1, 2],
          y: [5, 0.5],
          color: 0,
          dashed: true,
        },
      ],
    });
    expect(props.series).toHaveLength(2);
    const [points, line] = props.series;
    expect(points.style).toBe("markers");
    // non-finite points are dropped, the rest sorted by x
    expect(points.x).toEqual([2, 3]);
    expect(points.label).toBe("x");
    expect(line.label).toBeUndefined();
    expect(line.dash).toBe("dashed");
    expect(props.legend).toBe(false);
    // positive over more than a decade (0.2 to 5)
    expect(props.logY).toBe(true);
    expect(props.hLines[0].value).toBe(1.9);
  });

  it("fills bands between lower and upper and drops log scales for non-positive data", () => {
    const props = xyProps({
      ...base,
      series: [
        {
          label: "band",
          type: "band",
          x: [0, 1],
          y: [0, 1],
          lower: [-1, 0],
          upper: [1, 2],
          color: 2,
          dashed: false,
        },
      ],
    });
    expect(props.series[0].fillTo).toEqual([-1, 0]);
    expect(props.series[0].y).toEqual([1, 2]);
    expect(props.series[1].y).toEqual([0, 1]);
    expect(props.logY).toBe(false);
  });
});

describe("barProps", () => {
  it("stacks series over the union of categories", () => {
    const props = barProps({
      ...base,
      kind: "category",
      series: [
        {
          label: "estimated",
          type: "bar",
          x: ["k1", "k2"],
          y: [3, 2],
          color: 0,
          dashed: false,
        },
        {
          label: "fixed",
          type: "bar",
          x: ["k3"],
          y: [0.1],
          color: 7,
          dashed: false,
        },
      ],
    });
    expect(props.categories).toEqual(["k1", "k2", "k3"]);
    expect(props.stacks[0].values).toEqual([3, 2, 0]);
    expect(props.stacks[1].values).toEqual([0, 0, 0.1]);
    expect(props.stacks[1].color).toBe(PALETTE[7]);
  });
});

describe("progress charts", () => {
  it("builds traces and waterfalls per fit group", () => {
    const trace = traceChart({
      start: [
        [0, 10],
        [1, 2],
      ],
      "a/start": [[0.5, 1]],
    });
    expect(trace.series.map((s) => s.label)).toEqual(["start", "a/start"]);
    expect(trace.y.log).toBe(true);
    const fall = waterfallChart({ start: [1, 2, 5], empty: [] });
    expect(fall.series).toHaveLength(1);
    expect(fall.series[0].x).toEqual([1, 2, 3]);
  });

  it("draws a trace flat up to rounding with fixed limits, not a log axis", () => {
    // A refit starting at the optimum: its best objective moves by 1e-14,
    // which made PlotChart's tick loop endless
    const trace = traceChart({
      refit: [
        [0.01, 86.0007932579445],
        [0.02, 86.00079325794448],
      ],
    });
    const props = xyProps(trace);
    expect(props.logY).toBe(false);
    expect(props.yLim?.[0]).toBeCloseTo(81.7, 1);
    expect(props.yLim?.[1]).toBeCloseTo(90.3, 1);
    expect(props.xLim).toBeUndefined();
  });

  it("wraps colour indices", () => {
    expect(color(PALETTE.length)).toBe(PALETTE[0]);
    expect(color(-1)).toBe(PALETTE[PALETTE.length - 1]);
  });
});

describe("flatLimits", () => {
  it("fixes limits only for spreads below 1e-6 of the values", () => {
    const [lo, hi] = flatLimits([1, 1 + 1e-7])!;
    expect(lo).toBeCloseTo(0.95, 6);
    expect(hi).toBeCloseTo(1.05, 6);
    expect(flatLimits([1, 1 + 1e-5])).toBeUndefined();
    expect(flatLimits([0, 0])).toEqual([-1, 1]);
    expect(flatLimits([-2, Number.NaN, -2])).toEqual([-2.1, -1.9]);
    expect(flatLimits([Number.NaN])).toBeUndefined();
  });
});

describe("chart kinds of the MCMC and 2D-profile views", () => {
  const xy = (series: ChartSpec["series"]): ChartSpec => ({
    ...base,
    y: { label: "y", log: false },
    hlines: [],
    series,
  });

  it("colours scatter points by value, one legend entry per level", () => {
    const levels = scatterLevels({
      label: "Δ",
      type: "scatter",
      x: [0, 1, 2, 3],
      y: [1, 1, 1, null],
      value: [0, 5, 10, 3],
      color: 0,
      dashed: false,
    });
    // the point without y is dropped; lowest and highest value at the ends
    expect(levels.flatMap((l) => l.x)).toHaveLength(3);
    expect(levels[0].color).toBe(SEQUENTIAL[0]);
    expect(levels[0].x).toEqual([0]);
    expect(levels.at(-1)!.color).toBe(SEQUENTIAL.at(-1));
    expect(levels.at(-1)!.x).toEqual([2]);
    expect(levels.every((l) => l.style === "markers")).toBe(true);
    // equal values: one level
    const flat = scatterLevels({
      label: "Δ",
      type: "scatter",
      x: [0, 1],
      y: [1, 2],
      value: [2, 2],
      color: 0,
      dashed: false,
    });
    expect(flat).toHaveLength(1);
    const props = xyProps(
      xy([
        {
          label: "Δ",
          type: "scatter",
          x: [0, 1],
          y: [0, 1],
          value: [0, 1],
          color: 0,
          dashed: false,
        },
      ]),
    );
    expect(props.series).toHaveLength(2);
    expect(props.legend).toBe(true);
  });

  it("draws histograms as filled steps over their bin edges", () => {
    const hist = histogramSeries({
      label: "k1",
      type: "hist",
      x: [0, 1, 2],
      y: [0.25, 0.75],
      color: 0,
      dashed: false,
    })!;
    expect(hist.x).toEqual([0, 1, 1, 2]);
    expect(hist.y).toEqual([0.25, 0.25, 0.75, 0.75]);
    expect(hist.fillTo).toEqual([0, 0, 0, 0]);
    // edges and heights that don't match aren't drawn
    expect(
      histogramSeries({
        label: "k1",
        type: "hist",
        x: [0, 1],
        y: [1, 2],
        color: 0,
        dashed: false,
      }),
    ).toBeNull();
  });

  it("keeps the order of paths and draws hollow and custom markers", () => {
    const props = xyProps(
      xy([
        {
          label: "region",
          type: "path",
          x: [0, 1, 1, 0, 0],
          y: [0, 0, 1, 1, 0],
          color: 3,
          dashed: false,
        },
        {
          label: "boundary (open)",
          type: "points",
          x: [1],
          y: [2],
          marker: "o",
          hollow: true,
          color: 3,
          dashed: false,
        },
        {
          label: "optimum",
          type: "points",
          x: [0.5],
          y: [0.5],
          marker: "*",
          color: 0,
          dashed: false,
        },
      ]),
    );
    const [outline, open, optimum] = props.series;
    expect(outline.x).toEqual([0, 1, 1, 0, 0]);
    expect(outline.style).toBeUndefined();
    expect(open.markerFace).toBe("none");
    expect(open.markerEdge).toBe(PALETTE[3]);
    expect(optimum.marker).toBe("*");
    expect(optimum.markerFace).toBeUndefined();
  });
});

describe("palette", () => {
  it("has one light value per token and colours series from a given palette", () => {
    expect(PALETTE_TOKENS).toHaveLength(PALETTE.length);
    const dark = PALETTE.map((_, i) => `rgb(${i}, ${i}, ${i})`);
    expect(color(3, dark)).toBe(dark[3]);
    const props = xyProps(
      {
        ...base,
        series: [
          {
            label: "x",
            type: "line",
            x: [0, 1],
            y: [1, 2],
            color: 2,
            dashed: false,
          },
        ],
      },
      dark,
    );
    expect(props.series[0].color).toBe(dark[2]);
  });
});

describe("sequential ramp", () => {
  // design's backgrounds, parsed from its tokens.css: light-dark(light, dark)
  const tokensCss = readFileSync(
    createRequire(import.meta.url).resolve(
      "@computational-biology-aachen/design/tokens.css",
    ),
    "utf8",
  );
  function backgrounds(name: string): [string, string] {
    const m = tokensCss.match(
      new RegExp(`--${name}:\\s*light-dark\\(([^,]+),\\s*([^)]+)\\)`),
    );
    if (!m)
      throw new Error(`--${name} isn't a light-dark() pair in tokens.css`);
    return [m[1].trim(), m[2].trim()];
  }
  function rgb(c: string): number[] {
    const hex = c.match(/^#([0-9a-f]{6})$/i);
    if (hex) return [0, 2, 4].map((i) => parseInt(hex[1].slice(i, i + 2), 16));
    const m = c.match(/^rgb\((\d+), (\d+), (\d+)\)$/);
    if (!m) throw new Error(`unparsed colour ${c}`);
    return m.slice(1).map(Number);
  }
  function luminance(c: string): number {
    const [r, g, b] = rgb(c).map((v) => {
      const s = v / 255;
      return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
    });
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
  }
  function contrast(a: string, b: string): number {
    const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
    return (hi + 0.05) / (lo + 0.05);
  }
  const pairs = SEQUENTIAL_TOKENS.map((token) => {
    const m = token.match(/^light-dark\((rgb\([^)]+\)), (rgb\([^)]+\))\)$/);
    if (!m) throw new Error(`not a light-dark() pair: ${token}`);
    return [m[1], m[2]];
  });

  it("colours scatter levels from a given ramp in xyProps", () => {
    const ramp = SEQUENTIAL.map((_, i) => `rgb(${i}, 0, 0)`);
    const props = xyProps(
      {
        ...base,
        series: [
          {
            label: "Δ",
            type: "scatter",
            x: [0, 1],
            y: [1, 1],
            value: [0, 10],
            color: 0,
            dashed: false,
          },
        ],
      },
      PALETTE,
      ramp,
    );
    expect(props.series.map((s) => s.color)).toEqual([ramp[0], ramp.at(-1)]);
  });

  it("has one light value per token", () => {
    expect(pairs.map((p) => p[0])).toEqual(SEQUENTIAL);
  });

  it("is >= 3:1 against both backgrounds of each scheme", () => {
    for (const name of ["color-bg", "color-surface"]) {
      const [light, dark] = backgrounds(name);
      for (const [l, d] of pairs) {
        expect(contrast(l, light), `${l} on ${name}`).toBeGreaterThanOrEqual(3);
        expect(
          contrast(d, dark),
          `${d} on dark ${name}`,
        ).toBeGreaterThanOrEqual(3);
      }
    }
  });
});
