// Small dependency-free interaction helpers: toasts, chart tooltips, HUD
// sparklines and sortable tables. Pure helpers (parseCell, sortRows) are unit
// tested in test/core.test.mjs.

// ---------------------------------------------------------------- toasts
let toastRoot = null;
/** Short non-blocking notice. kind: info | ok | safety | error */
export function toast(msg, kind = "info", ms = 3200) {
  if (typeof document === "undefined") return;
  if (!toastRoot) {
    toastRoot = document.createElement("div");
    toastRoot.className = "toasts"; toastRoot.setAttribute("role", "status"); toastRoot.setAttribute("aria-live", "polite");
    document.body.append(toastRoot);
  }
  const t = document.createElement("div");
  t.className = `toast ${kind}`; t.textContent = msg;
  toastRoot.append(t);
  while (toastRoot.children.length > 4) toastRoot.firstChild.remove();
  const close = () => { t.classList.add("out"); setTimeout(() => t.remove(), 260); };
  t.addEventListener("click", close);
  setTimeout(close, ms);
}

// ---------------------------------------------------------------- tooltip
let tip = null;
function tipEl() {
  if (!tip) { tip = document.createElement("div"); tip.className = "tooltip"; tip.setAttribute("role", "tooltip"); document.body.append(tip); }
  return tip;
}
export function showTip(html, x, y) {
  const t = tipEl(); t.innerHTML = html; t.classList.add("show");
  const r = t.getBoundingClientRect();
  t.style.left = `${Math.max(8, Math.min(window.innerWidth - r.width - 8, x + 12))}px`;
  t.style.top = `${Math.max(8, y - r.height - 10)}px`;
}
export function hideTip() { tip?.classList.remove("show"); }

/** Hover/tap tooltips on every element of `svg` that carries data-tip; the
 *  hovered bar is highlighted and the rest dimmed. */
export function attachChartTips(svg) {
  const move = (e) => {
    const target = e.target.closest?.("[data-tip]");
    svg.querySelectorAll(".hot").forEach((x) => x !== target && x.classList.remove("hot"));
    if (!target) { svg.classList.remove("dim"); hideTip(); return; }
    target.classList.add("hot"); svg.classList.add("dim");
    showTip(target.dataset.tip, e.clientX, e.clientY);
  };
  svg.addEventListener("pointermove", move);
  svg.addEventListener("pointerdown", move);
  svg.addEventListener("pointerleave", () => { svg.classList.remove("dim"); svg.querySelectorAll(".hot").forEach((x) => x.classList.remove("hot")); hideTip(); });
}

// ---------------------------------------------------------------- sparkline
/** Rolling history of a HUD value, drawn behind the number. */
export class Sparkline {
  constructor(canvas, n = 90) { this.c = canvas; this.n = n; this.v = []; }
  push(x) {
    if (!Number.isFinite(x)) return;
    this.v.push(x); if (this.v.length > this.n) this.v.shift();
  }
  clear() { this.v = []; this.draw(); }
  draw(color = "#2dd4bf") {
    const c = this.c, g = c.getContext("2d"), W = (c.width = c.clientWidth || 100), H = (c.height = c.clientHeight || 22);
    g.clearRect(0, 0, W, H);
    if (this.v.length < 2) return;
    let lo = Math.min(...this.v), hi = Math.max(...this.v);
    if (hi - lo < 1e-9) { hi += 1; lo -= 1; }
    g.beginPath();
    this.v.forEach((y, i) => {
      const X = (i / (this.n - 1)) * W, Y = H - 2 - ((y - lo) / (hi - lo)) * (H - 4);
      i ? g.lineTo(X, Y) : g.moveTo(X, Y);
    });
    g.strokeStyle = color; g.lineWidth = 1.5; g.stroke();
    g.lineTo(((this.v.length - 1) / (this.n - 1)) * W, H); g.lineTo(0, H); g.closePath();
    g.globalAlpha = 0.18; g.fillStyle = color; g.fill(); g.globalAlpha = 1;
  }
}

// ---------------------------------------------------------------- sortable tables
/** "60.6%" / "0.249" / "2.1×" / "–" -> number (NaN when not numeric). Cells are
 *  produced with toFixed (always "." decimals); locale-grouped integers carry
 *  their raw value in data-v instead. */
export function parseCell(s) {
  const t = String(s).trim().replace(/\s/g, "").replace(/%|×|x$/g, "");
  if (t === "" || t === "–" || t === "-") return NaN;
  const m = t.match(/^[+-]?\d*\.?\d+(e[+-]?\d+)?/i);
  return m ? parseFloat(m[0]) : NaN;
}
/** Stable sort of rows (arrays of cell text) by column; numbers before text,
 *  non-numeric cells last in either direction. */
export function sortRows(rows, col, dir = 1) {
  return rows.map((r, i) => [r, i]).sort(([a, i], [b, j]) => {
    const x = parseCell(a[col]), y = parseCell(b[col]);
    const nx = Number.isNaN(x), ny = Number.isNaN(y);
    if (nx && ny) return dir * String(a[col]).localeCompare(String(b[col])) || i - j;
    if (nx) return 1;
    if (ny) return -1;
    return dir * (x - y) || i - j;
  }).map(([r]) => r);
}
/** Click a header to sort ascending, again for descending, a third time to restore. */
export function makeSortable(table) {
  const tbody = table.tBodies[0];
  const original = [...tbody.rows];
  const ths = [...table.tHead.rows[0].cells];
  ths.forEach((th, col) => {
    th.tabIndex = 0;
    const go = () => {
      const cur = th.getAttribute("aria-sort");
      const next = cur === "ascending" ? "descending" : cur === "descending" ? null : "ascending";
      ths.forEach((h) => h.removeAttribute("aria-sort"));
      let rows = original;
      if (next) {
        th.setAttribute("aria-sort", next);
        // data-v holds the raw number for locale-formatted cells ("35.076" is 35076 in id-ID)
        const cells = original.map((tr) => [...tr.cells].map((c) => c.dataset.v ?? c.textContent));
        const order = sortRows(cells.map((c, i) => [...c, i]), col, next === "ascending" ? 1 : -1);
        rows = order.map((r) => original[r[r.length - 1]]);
      }
      tbody.replaceChildren(...rows);
    };
    th.addEventListener("click", go);
    th.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } });
  });
}
