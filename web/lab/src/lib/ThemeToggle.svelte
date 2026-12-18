<!--
  @component
  System / light / dark colour scheme of the lab, kept in localStorage and
  in sync with other tabs of the lab.
-->
<script lang="ts">
  import {
    colorScheme,
    parseTheme,
    setTheme,
    storedTheme,
    THEME_KEY,
    type Theme,
  } from "./theme.js";

  const OPTIONS: { value: Theme; label: string }[] = [
    { value: "system", label: "System" },
    { value: "light", label: "Light" },
    { value: "dark", label: "Dark" },
  ];

  let theme = $state<Theme>(storedTheme());
  let systemDark = $state(false);

  $effect(() => {
    const media = matchMedia("(prefers-color-scheme: dark)");
    systemDark = media.matches;
    const onMedia = (e: MediaQueryListEvent) => (systemDark = e.matches);
    // a choice made in another tab of the lab
    const onStorage = (e: StorageEvent) => {
      if (e.key !== THEME_KEY && e.key !== null) return;
      theme = parseTheme(e.newValue);
      document.documentElement.style.colorScheme = colorScheme(theme);
    };
    media.addEventListener("change", onMedia);
    window.addEventListener("storage", onStorage);
    return () => {
      media.removeEventListener("change", onMedia);
      window.removeEventListener("storage", onStorage);
    };
  });
</script>

<fieldset class="toggle">
  <legend class="visually-hidden">Theme</legend>
  {#each OPTIONS as option (option.value)}
    <label
      title={option.value === "system"
        ? `Follow the system (currently ${systemDark ? "dark" : "light"})`
        : undefined}
    >
      <input
        type="radio"
        name="theme"
        value={option.value}
        checked={theme === option.value}
        onchange={() => {
          theme = option.value;
          setTheme(option.value);
        }}
      />
      {option.label}
    </label>
  {/each}
</fieldset>

<style>
  .toggle {
    display: inline-flex;
    margin: 0;
    border: 1px solid var(--color-border);
    border-radius: var(--radius-full);
    padding: 2px;
    font-size: var(--text-sm);
  }
  label {
    position: relative;
    cursor: pointer;
    border-radius: var(--radius-full);
    padding: var(--space-1) var(--space-3);
    color: var(--color-text-muted);
    white-space: nowrap;
  }
  label:has(input:checked) {
    background: var(--color-primary);
    color: var(--color-text-inverse);
  }
  label:has(input:focus-visible) {
    outline: 2px solid var(--color-primary);
    outline-offset: 2px;
  }
  input {
    position: absolute;
    opacity: 0;
    cursor: pointer;
    margin: 0;
    inset: 0;
  }
  .visually-hidden {
    position: absolute;
    clip-path: inset(50%);
    width: 1px;
    height: 1px;
    overflow: hidden;
    white-space: nowrap;
  }
</style>
