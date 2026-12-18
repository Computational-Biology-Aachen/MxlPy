// Colour scheme of the lab: the system's, or light or dark pinned by the
// user. Applied as `color-scheme` on :root, which the design tokens
// (light-dark()) follow; app.html applies the stored choice before the
// first paint.

export type Theme = "system" | "light" | "dark";

export const THEME_KEY = "mxlpy-lab-theme";

export function parseTheme(value: string | null | undefined): Theme {
  return value === "light" || value === "dark" ? value : "system";
}

/** The `color-scheme` of a theme. */
export function colorScheme(theme: Theme): string {
  return theme === "system" ? "light dark" : theme;
}

export function storedTheme(): Theme {
  try {
    return parseTheme(localStorage.getItem(THEME_KEY));
  } catch {
    return "system";
  }
}

/** Apply a theme and remember it (the system's: forget the choice). */
export function setTheme(theme: Theme): void {
  document.documentElement.style.colorScheme = colorScheme(theme);
  try {
    if (theme === "system") localStorage.removeItem(THEME_KEY);
    else localStorage.setItem(THEME_KEY, theme);
  } catch {
    // site data blocked: the theme still applies to this page
  }
}
