import { useEffect, useState } from "react";

export interface Theme {
  key: string;
  label: string;
}

// Keep in sync with the [data-theme="..."] blocks in themes.css.
export const THEMES: Theme[] = [
  { key: "default", label: "Default" },
  { key: "retro", label: "Retro 95" },
  { key: "maximalism", label: "Maximalism" },
  { key: "handdrawn", label: "Hand-drawn" },
  { key: "vaporwave", label: "Vaporwave" },
  { key: "clay", label: "Claymorphism" },
  { key: "cyberpunk", label: "Cyberpunk" },
  { key: "neobrutalism", label: "Neo-brutalism" },
  { key: "terminal", label: "Terminal" },
];

export const DEFAULT_THEME = THEMES[0].key;
const STORAGE_KEY = "clipper.theme";

export function applyTheme(key: string): void {
  document.documentElement.setAttribute("data-theme", key);
}

export function loadTheme(): string {
  const saved = localStorage.getItem(STORAGE_KEY);
  return saved && THEMES.some((t) => t.key === saved) ? saved : DEFAULT_THEME;
}

/** React hook: current theme + setter, persisted to localStorage. */
export function useTheme(): [string, (key: string) => void] {
  const [theme, setThemeState] = useState<string>(() => loadTheme());

  useEffect(() => {
    applyTheme(theme);
    localStorage.setItem(STORAGE_KEY, theme);
  }, [theme]);

  return [theme, setThemeState];
}
