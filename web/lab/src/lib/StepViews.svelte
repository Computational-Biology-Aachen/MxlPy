<!--
  @component
  The findings, charts and tables of a step (mxlpy.lab.views.step_view),
  shared by the step pages and the HTML report. `children` goes between the
  findings and the charts (the step page's review gate).
-->
<script lang="ts">
  import type { Snippet } from "svelte";
  import type { StepView } from "./api.js";
  import Chart from "./Chart.svelte";
  import DataTable from "./DataTable.svelte";
  import Panel from "./Panel.svelte";

  let { view, children }: { view: StepView; children?: Snippet } = $props();
</script>

{#if view.result && view.result.messages.length > 0}
  <Panel
    title="Summary"
    titleId={`summary-${view.step}`}
  >
    <ul class="messages">
      {#each view.result.messages as message, i (i)}
        <li>{message}</li>
      {/each}
    </ul>
  </Panel>
{/if}
{@render children?.()}
{#if view.charts.length > 0}
  <div class="charts">
    {#each view.charts as spec (spec.id)}
      <Chart spec={spec} />
    {/each}
  </div>
{/if}
{#if view.tables.length > 0}
  <div class="tables">
    {#each view.tables as spec (spec.id)}
      <DataTable
        spec={spec}
        idPrefix={`${view.step}-`}
      />
    {/each}
  </div>
{/if}

<style>
  .messages {
    display: flex;
    flex-direction: column;
    gap: var(--space-1);
    margin: 0;
    padding-left: var(--space-4);
  }
  .charts {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(min(100%, 24rem), 1fr));
    gap: var(--space-4);
  }
  .tables {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(min(100%, 28rem), 1fr));
    align-items: start;
    gap: var(--space-4);
  }
</style>
