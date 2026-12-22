import { THEMES } from "../themes";

export function ThemeSwitcher({
  theme,
  onChange,
}: {
  theme: string;
  onChange: (key: string) => void;
}) {
  return (
    <label className="theme-switcher" title="UI theme">
      <span className="theme-swatch" aria-hidden />
      <select
        value={theme}
        onChange={(e) => onChange(e.target.value)}
        aria-label="Choose UI theme"
      >
        {THEMES.map((t) => (
          <option key={t.key} value={t.key}>
            {t.label}
          </option>
        ))}
      </select>
    </label>
  );
}
