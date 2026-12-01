// Three UI themes (dark / light / warm) selected by <html data-theme>. Only the
// UI chrome is themed: the 3-D scene keeps the environment's own colors because
// the HSV object detector reads that render (see CLAUDE.md, vision gotchas).
export const THEMES = ["dark", "light", "warm"];
export const THEME_LABEL = { dark: "Gelap", light: "Terang", warm: "Hangat" };
export const THEME_COLOR = { dark: "#0a0f15", light: "#f5f7fa", warm: "#f3ead7" }; // <meta name=theme-color>
const KEY = "qivla.theme";

/** Stored choice if valid, else the OS preference (light only when the OS asks
 *  for it; dark is the default). Must agree with public/theme-boot.js. */
export function resolveTheme(stored, prefersLight) {
  return THEMES.includes(stored) ? stored : prefersLight ? "light" : "dark";
}
export const nextTheme = (t) => THEMES[(THEMES.indexOf(t) + 1) % THEMES.length];

function readStored() { try { return localStorage.getItem(KEY); } catch { return null; } }
function store(t) { try { localStorage.setItem(KEY, t); } catch { /* private mode: theme just isn't remembered */ } }

export function applyTheme(t, { persist = true } = {}) {
  document.documentElement.dataset.theme = t;
  document.querySelector('meta[name="theme-color"]')?.setAttribute("content", THEME_COLOR[t]);
  document.querySelectorAll("[data-theme-btn]").forEach((b) => {
    const on = b.dataset.themeBtn === t;
    b.classList.toggle("on", on); b.setAttribute("aria-checked", String(on));
  });
  if (persist) store(t);
  document.dispatchEvent(new CustomEvent("themechange", { detail: t }));
}
export const currentTheme = () => document.documentElement.dataset.theme || "dark";

export function initTheme() {
  const mq = window.matchMedia?.("(prefers-color-scheme: light)");
  applyTheme(resolveTheme(readStored(), !!mq?.matches), { persist: false });
  // follow the OS until the user picks a theme explicitly
  mq?.addEventListener?.("change", (e) => { if (!THEMES.includes(readStored())) applyTheme(e.matches ? "light" : "dark", { persist: false }); });
  document.querySelectorAll("[data-theme-btn]").forEach((b) => b.addEventListener("click", () => applyTheme(b.dataset.themeBtn)));
}
