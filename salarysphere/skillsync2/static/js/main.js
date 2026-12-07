// SalarySphere v2 — Main JS

// ── Theme ────────────────────────────────────────────────────────────────
const html = document.documentElement;
const saved = localStorage.getItem("theme") || "dark";
html.setAttribute("data-theme", saved);
document.getElementById("themeToggle").querySelector(".theme-icon").textContent = saved === "dark" ? "☀" : "☾";

document.getElementById("themeToggle").addEventListener("click", () => {
  const cur = html.getAttribute("data-theme");
  const next = cur === "dark" ? "light" : "dark";
  html.setAttribute("data-theme", next);
  localStorage.setItem("theme", next);
  document.querySelector(".theme-icon").textContent = next === "dark" ? "☀" : "☾";
});

// ── Mobile Nav ───────────────────────────────────────────────────────────
document.getElementById("hamburger").addEventListener("click", () => {
  document.getElementById("mobileMenu").classList.toggle("open");
});

// ── Active nav link ──────────────────────────────────────────────────────
document.querySelectorAll(".nav-link").forEach(link => {
  const href = link.getAttribute("href");
  if (href === location.pathname || (href !== "/" && location.pathname.startsWith(href))) {
    link.classList.add("active");
  }
});

// ── Chart.js Global Defaults ─────────────────────────────────────────────
if (typeof Chart !== "undefined") {
  const isDark = () => document.documentElement.getAttribute("data-theme") === "dark";
  Chart.defaults.color = "#9B8FC0";
  Chart.defaults.borderColor = "rgba(255,255,255,0.07)";
  Chart.defaults.font.family = "'Inter', system-ui, sans-serif";
  Chart.defaults.font.size = 12;
  Chart.defaults.plugins.tooltip.backgroundColor = "#1C1829";
  Chart.defaults.plugins.tooltip.borderColor = "rgba(124,58,237,0.4)";
  Chart.defaults.plugins.tooltip.borderWidth = 1;
  Chart.defaults.plugins.tooltip.titleColor = "#F0ECF9";
  Chart.defaults.plugins.tooltip.bodyColor = "#9B8FC0";
  Chart.defaults.plugins.tooltip.padding = 10;
  Chart.defaults.plugins.tooltip.cornerRadius = 8;
  Chart.defaults.plugins.legend.labels.usePointStyle = true;
  Chart.defaults.plugins.legend.labels.padding = 16;
}

// ── Helpers ──────────────────────────────────────────────────────────────
function fmtNum(n) {
  if (!n && n !== 0) return "–";
  return Number(n).toLocaleString();
}

function showAlert(container, type, msg) {
  const icons = { success: "✓", warning: "⚠", error: "✕", info: "ℹ" };
  container.innerHTML = `<div class="alert alert-${type}"><span>${icons[type]||"ℹ"}</span><span>${msg}</span></div>`;
  container.classList.remove("hidden");
}

// ── Tab system ───────────────────────────────────────────────────────────
window.showTab = function(id, btn) {
  const parent = btn ? btn.closest(".tab-section") : document;
  const sel = parent || document;
  sel.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
  sel.querySelectorAll(".tab-content").forEach(t => t.classList.remove("active"));
  if (btn) btn.classList.add("active");
  const el = document.getElementById(id);
  if (el) { el.classList.add("active"); el.classList.add("anim-up"); }
};
