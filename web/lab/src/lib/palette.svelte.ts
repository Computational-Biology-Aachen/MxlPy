// The chart colours in the page's colour scheme. PALETTE_TOKENS and
// SEQUENTIAL_TOKENS are light-dark() values, but Chart.js draws on a canvas, which can't read CSS
// variables: each token is resolved to rgb() through a hidden probe (reading
// its `color` resolves var() and light-dark() against the used scheme), and
// again whenever the scheme may have changed.

import { createSubscriber } from "svelte/reactivity";
import {
  PALETTE,
  PALETTE_TOKENS,
  SEQUENTIAL,
  SEQUENTIAL_TOKENS,
} from "./charts.js";

/**
 * Calls `onChange` when the used scheme may have changed: the system's
 * preference, print (which forces light) or `color-scheme` set on :root
 * (the theme toggle, app.html, the report).
 */
function watchScheme(onChange: () => void): () => void {
  const queries = [
    matchMedia("(prefers-color-scheme: dark)"),
    matchMedia("print"),
  ];
  for (const query of queries) query.addEventListener("change", onChange);
  const observer = new MutationObserver(onChange);
  observer.observe(document.documentElement, {
    attributes: true,
    attributeFilter: ["style", "class"],
  });
  return () => {
    for (const query of queries) query.removeEventListener("change", onChange);
    observer.disconnect();
  };
}

const subscribe = createSubscriber((update) => watchScheme(update));

/** `tokens` as rgb() in the current scheme (re-read reactively). */
function resolve(tokens: string[], fallback: string[]): string[] {
  if (typeof document === "undefined") return fallback;
  subscribe();
  // One probe per colour, all inserted at once: a single style recalc
  const probes = tokens.map((token) => {
    const probe = document.createElement("span");
    probe.style.display = "none";
    probe.style.color = token;
    return probe;
  });
  document.body.append(...probes);
  const colors = probes.map((probe) => getComputedStyle(probe).color);
  for (const probe of probes) probe.remove();
  return colors;
}

/** The series colours (PALETTE_TOKENS) in the current scheme. */
export function chartPalette(): string[] {
  return resolve(PALETTE_TOKENS, PALETTE);
}

/** The scatter value ramp (SEQUENTIAL_TOKENS) in the current scheme. */
export function sequentialPalette(): string[] {
  return resolve(SEQUENTIAL_TOKENS, SEQUENTIAL);
}
