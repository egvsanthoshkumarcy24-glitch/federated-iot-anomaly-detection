// Live-demo design system for the platform pages: Chart.js styled like the live demo's charts (ui.js), and the
// animated FedAvg topology (connectors drawn by ui.js). Loaded after chart.umd.min.js and /demo-ui/ui.js.
const Theme = (() => {
  const C = {
    green: "#6ea72e", greenLight: "#8cc444", orange: "#e5833a", blue: "#3d7ea6", purple: "#8a5cc2",
    mustard: "#c49a00", teal: "#2f8f83", red: "#d9503c", grey: "#a1a69d", ink: "#141813", ink2: "#353b33",
    muted: "#6b7268", grid: "#eceee9", line: "#d9dcd4",
  };
  const PALETTE = [C.green, C.orange, C.blue, C.purple, C.mustard, C.teal, C.red, "#7a8b2e"];
  const SANS = '"Plus Jakarta Sans", Inter, system-ui, sans-serif';
  const MONO = '"JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace';
  const reduced = () => window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches;

  if (window.Chart) {
    const d = Chart.defaults;
    d.font.family = SANS; d.font.size = 11; d.color = C.muted;
    d.borderColor = C.grid;
    d.animation.duration = reduced() ? 0 : 900; d.animation.easing = "easeOutCubic";
    d.elements.line.borderWidth = 2.2; d.elements.line.tension = 0.35; d.elements.line.borderCapStyle = "round";
    d.elements.point.radius = 0; d.elements.point.hoverRadius = 5; d.elements.point.hitRadius = 8;
    d.elements.point.backgroundColor = "#fff"; d.elements.point.borderWidth = 2;
    d.elements.bar.borderRadius = 4; d.elements.bar.borderSkipped = "start";
    for (const s of ["linear", "category", "logarithmic", "time"]) {
      const sc = d.scales[s]; if (!sc) continue;
      sc.grid = {...(sc.grid || {}), color: C.grid, tickColor: "transparent"};
      sc.border = {...(sc.border || {}), dash: [2, 4], color: C.line};
      sc.ticks = {...(sc.ticks || {}), color: C.grey, font: {family: MONO, size: 10}, padding: 6};
    }
    d.plugins.legend.labels = {...d.plugins.legend.labels, usePointStyle: true, pointStyle: "circle", boxWidth: 7, boxHeight: 7,
      padding: 14, color: C.ink2, font: {family: SANS, size: 11.5, weight: 500}};
    Object.assign(d.plugins.tooltip, {backgroundColor: C.ink, titleColor: "#fff", bodyColor: "#e9ece6", borderWidth: 0, padding: 10,
      cornerRadius: 10, titleFont: {family: SANS, weight: 600, size: 12}, bodyFont: {family: MONO, size: 11}, boxPadding: 4, usePointStyle: true});

    // Live-demo end markers: a hollow circle on the last point of every line, with a slow pulse ring.
    const PULSE_MS = 2200;
    const live = new Set();
    Chart.register({
      id: "demoEndPulse",
      afterDatasetsDraw(chart) {
        if (chart.config.type !== "line") return;
        const g = chart.ctx, t = (performance.now() % PULSE_MS) / PULSE_MS;
        let any = false;
        chart.data.datasets.forEach((ds, i) => {
          const meta = chart.getDatasetMeta(i);
          if (meta.hidden || ds.showLine === false || ds.noEndMarker) return;
          const pts = meta.data.filter((p, k) => ds.data[k] != null && Number.isFinite(p.x) && Number.isFinite(p.y));
          const p = pts[pts.length - 1]; if (!p) return;
          const col = ds.borderColor || C.green;
          any = true;
          g.save();
          if (!reduced()) {
            g.globalAlpha = (1 - t) * 0.45; g.strokeStyle = col; g.lineWidth = 2;
            g.beginPath(); g.arc(p.x, p.y, 4 + t * 9, 0, Math.PI * 2); g.stroke();
          }
          g.globalAlpha = 1; g.fillStyle = "#fff"; g.strokeStyle = col; g.lineWidth = 2;
          g.beginPath(); g.arc(p.x, p.y, 4, 0, Math.PI * 2); g.fill(); g.stroke();
          g.restore();
        });
        if (any) live.add(chart); else live.delete(chart);
      },
    });
    // one shared ticker redraws charts with end markers (~30 fps, paused when the tab is hidden)
    let last = 0;
    (function tick(now) {
      if (!reduced() && !document.hidden && now - last > 33) {
        last = now;
        live.forEach((ch) => {
          if (!ch.canvas || !ch.canvas.isConnected) { live.delete(ch); return; }
          if (ch.canvas.offsetParent && !ch.animating) ch.draw();
        });
      }
      requestAnimationFrame(tick);
    })(0);
  }

  // ---------- FedAvg topology (same component as the live demo / v2 coordinator) ----------
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
  const ICON = (window.UI && UI.ICONS) || {};
  function node(id, icon, title, tag, tagCls, chips, cls = "") {
    return `<article class="fd-node ${cls}" data-node="${id}"><div class="fd-head"><span class="fd-icon">${icon || ""}</span>
      <strong title="${esc(title)}">${esc(title)}</strong>${tag ? `<span class="tag ${tagCls || ""}">${esc(tag)}</span>` : ""}</div>
      ${chips && chips.length ? `<div class="fd-chips">${chips.map((c) => `<span>${esc(c)}</span>`).join("")}</div>` : ""}</article>`;
  }
  function server(title, sub, kv, foot) {
    return `<article class="fd-node fd-server" data-node="server"><div class="fd-head"><span class="fd-icon dark">${ICON.server || ""}</span>
      <div><strong>${esc(title)}</strong><small>${esc(sub)}</small></div></div>
      <dl class="fd-kv">${kv.map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`).join("")}</dl>
      ${foot ? `<p class="fd-foot">${esc(foot)}</p>` : ""}</article>`;
  }
  // root: element with class flow-diagram. cols: [{title, html}] x3. edges: [{from, to, tone, label}]
  function topology(root, cols, edges) {
    if (!root) return;
    root.innerHTML = `<svg class="flow-lines" aria-hidden="true"></svg><div class="flow-labels"></div>` +
      cols.map((c, i) => `<div class="fd-col${i === 1 ? " fd-mid" : ""}"><div class="fd-col-title">${esc(c.title)}</div><div class="fd-stack">${c.html}</div></div>`).join("");
    root._edges = edges;
    requestAnimationFrame(() => window.UI && UI.drawConnectors(root, edges));
  }
  function redraw() {
    document.querySelectorAll(".flow-diagram").forEach((r) => { if (r._edges && window.UI) UI.drawConnectors(r, r._edges); });
  }
  let rt;
  addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(redraw, 150); });
  if (document.fonts) document.fonts.ready.then(redraw);

  return {C, PALETTE, node, server, topology, redraw, icons: ICON};
})();
