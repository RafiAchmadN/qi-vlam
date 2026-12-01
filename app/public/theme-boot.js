// Runs before first paint (blocking, tiny) so the page never flashes the wrong
// theme. External file because the hardened server's CSP forbids inline scripts.
(function () {
  var t = null;
  try { t = localStorage.getItem("qivla.theme"); } catch (e) { /* storage blocked */ }
  if (t !== "dark" && t !== "light" && t !== "warm") {
    t = window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
  }
  document.documentElement.setAttribute("data-theme", t);
})();
