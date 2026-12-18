<!--
  @component
  The read-only HTML report of a lab run (mxlpy.lab.report): every step's
  status, decision, findings, charts and tables, drawn by the same
  components as the lab.
-->
<script lang="ts">
  import { formatSeconds, formatValue, stepBadge } from "../lib/api.js";
  import type { ReportData } from "../lib/api.js";
  import StatusBadge from "../lib/StatusBadge.svelte";
  import StepViews from "../lib/StepViews.svelte";

  let { data }: { data: ReportData } = $props();
</script>

<main>
  <header>
    <h1>Fitting lab</h1>
    <p class="muted">
      <span class="run-dir">{data.run_dir}</span>
      · computing time {formatSeconds(data.overview.active_time)}
      {#if data.overview.time_budget !== null}
        of {formatSeconds(data.overview.time_budget)}
      {/if}
    </p>
  </header>
  {#each data.steps as view (view.step)}
    {@const badge = stepBadge(view, false, false)}
    <section aria-labelledby={`step-${view.step}`}>
      <hgroup>
        <h2 id={`step-${view.step}`}>{view.number} · {view.title}</h2>
        <p class="status">
          <StatusBadge tone={badge.tone}>{badge.text}</StatusBadge>
          {#if view.result}<span>
              {formatSeconds(view.result.duration)}
            </span>{/if}
          {#if view.result && !view.current}<span>outdated</span>{/if}
        </p>
      </hgroup>
      {#if view.result === null}
        <p class="muted">Not run.</p>
      {:else if view.result.skipped}
        <p class="muted">Not needed in this run.</p>
      {:else}
        {#if view.decision}
          <dl class="decision">
            <dt>Decision ({view.decision.source})</dt>
            {#each Object.entries(view.decision.values) as [key, value] (key)}
              <dd><span class="key">{key}</span> {formatValue(value)}</dd>
            {/each}
          </dl>
        {/if}
        <StepViews view={view} />
      {/if}
    </section>
  {/each}
</main>

<style>
  main {
    display: flex;
    flex-direction: column;
    gap: var(--space-8);
    margin: 0 auto;
    padding: var(--space-6) var(--space-4);
    max-width: 1200px;
  }
  h1 {
    margin: 0;
    color: var(--color-primary);
    font-size: var(--text-h1);
  }
  section {
    display: flex;
    flex-direction: column;
    gap: var(--space-4);
    break-inside: auto;
  }
  hgroup {
    display: flex;
    flex-direction: column;
    gap: var(--space-1);
    border-bottom: 1px solid var(--color-border);
    padding-bottom: var(--space-2);
  }
  h2 {
    margin: 0;
  }
  .status {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--space-1) var(--space-3);
    margin: 0;
    color: var(--color-text-muted);
    font-size: var(--text-sm);
  }
  .muted {
    margin: 0;
    color: var(--color-text-muted);
  }
  .run-dir {
    font-family: var(--font-mono);
    overflow-wrap: anywhere;
  }
  .decision {
    display: flex;
    flex-wrap: wrap;
    gap: var(--space-1) var(--space-4);
    margin: 0;
    font-size: var(--text-sm);
  }
  .decision dt {
    color: var(--color-text-muted);
  }
  .decision dd {
    margin: 0;
  }
  .key {
    color: var(--color-text-muted);
    font-family: var(--font-mono);
  }
  @media print {
    main :global(:is(figure, .panel)) {
      break-inside: avoid;
    }
  }
</style>
