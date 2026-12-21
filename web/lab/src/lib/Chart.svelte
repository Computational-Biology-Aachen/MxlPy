<!--
  @component
  A chart of mxlpy.lab.views: x-y charts with PlotChart, categories with
  StackedBarChart, and grids of charts (corner plots) as a matrix of these.
  `compact` draws a cell of a grid: no card, a smaller plot.
-->
<script lang="ts">
  import PlotChart from "@computational-biology-aachen/design/PlotChart.svelte";
  import StackedBarChart from "@computational-biology-aachen/design/StackedBarChart.svelte";
  import type { ChartSpec } from "./api.js";
  import Chart from "./Chart.svelte";
  import { barProps, xyProps } from "./charts.js";
  import { chartPalette, sequentialPalette } from "./palette.svelte.js";

  let { spec, compact = false }: { spec: ChartSpec; compact?: boolean } =
    $props();

  // Series colours (dark RWTH variants in dark mode) and the scatter value
  // ramp follow the colour scheme
  let palette = $derived(chartPalette());
  let sequential = $derived(sequentialPalette());
  let xy = $derived(
    spec.kind === "xy" ? xyProps(spec, palette, sequential) : null,
  );
  let bars = $derived(
    spec.kind === "category" ? barProps(spec, palette) : null,
  );
  let cells = $derived(spec.kind === "grid" ? (spec.cells ?? []) : null);
</script>

<figure
  class:compact={compact}
  class:wide={cells !== null}
>
  <figcaption>
    {spec.title}
    {#if spec.note}<span class="note">{spec.note}</span>{/if}
  </figcaption>
  {#if cells && cells.length > 0}
    <div
      class="cells"
      style:--n={cells.length}
    >
      {#each cells as row, i (i)}
        {#each row as cell, j (j)}
          {#if cell}
            <Chart
              spec={cell}
              compact
            />
          {:else}
            <div aria-hidden="true"></div>
          {/if}
        {/each}
      {/each}
    </div>
  {:else}
    <div class="plot">
      {#if xy && xy.series.length > 0}
        <PlotChart
          series={xy.series}
          xLabel={xy.xLabel}
          yLabel={xy.yLabel}
          logX={xy.logX}
          logY={xy.logY}
          xLim={xy.xLim}
          yLim={xy.yLim}
          hLines={xy.hLines}
          legend={compact ? false : xy.legend}
          margin={0.05}
        />
      {:else if bars && bars.categories.length > 0}
        <StackedBarChart
          categories={bars.categories}
          stacks={bars.stacks}
          yLabel={bars.yLabel}
        />
      {:else}
        <p class="empty">No data yet</p>
      {/if}
    </div>
  {/if}
</figure>

<style>
  figure {
    display: flex;
    flex-direction: column;
    gap: var(--space-3);
    margin: 0;
    box-shadow: var(--shadow-sm);
    border-radius: var(--radius-lg);
    background: var(--color-surface);
    padding: var(--space-4) var(--space-4) var(--space-3);
    min-width: 0;
  }
  figure.wide {
    grid-column: 1 / -1;
  }
  figure.compact {
    gap: var(--space-1);
    box-shadow: none;
    padding: 0;
  }
  figcaption {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: var(--space-1) var(--space-3);
    font-weight: var(--weight-medium);
    font-size: var(--text-sm);
  }
  .compact figcaption {
    color: var(--color-text-muted);
  }
  .note {
    color: var(--color-text-muted);
    font-weight: normal;
  }
  .cells {
    display: grid;
    grid-template-columns: repeat(var(--n), minmax(0, 1fr));
    gap: var(--space-2);
  }
  .plot {
    position: relative;
    min-height: 300px;
  }
  .compact .plot {
    min-height: 180px;
  }
  .empty {
    display: grid;
    place-items: center;
    margin: 0;
    height: 300px;
    color: var(--color-text-muted);
    font-size: var(--text-sm);
  }
  .compact .empty {
    height: 180px;
  }
</style>
