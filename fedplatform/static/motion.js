// Shared motion helpers for the host console and the company portal:
// toasts, count-up numbers, confetti, and the live federation network canvas.
const Motion = (() => {
  const reduced = () => window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches;

  // ---------- toasts ----------
  function toast(html, kind = "", icon = "•", sub = "") {
    let box = document.getElementById("toasts");
    if (!box) { box = document.createElement("div"); box.id = "toasts"; document.body.appendChild(box); }
    const t = document.createElement("div");
    t.className = "toast " + kind;
    t.innerHTML = `<div class="ti">${icon}</div><div>${html}${sub ? `<div class="tt">${sub}</div>` : ""}</div>`;
    box.appendChild(t);
    while (box.children.length > 4) box.firstChild.remove();
    setTimeout(() => { t.classList.add("out"); setTimeout(() => t.remove(), 420); }, 4800);
  }

  // ---------- count-up ----------
  // Animates the text of `el` from the number `from` to the number in `to` (a string such as "0.912" or "12,400"),
  // keeping its decimals and thousands separators.
  function countUp(el, from, to, ms = 900) {
    const target = parseFloat(String(to).replace(/,/g, ""));
    if (!Number.isFinite(target) || !Number.isFinite(from) || from === target || reduced()) { el.textContent = to; return; }
    const dec = (String(to).split(".")[1] || "").replace(/\D.*$/, "").length;
    const sep = String(to).includes(",");
    const t0 = performance.now();
    const step = now => {
      const p = Math.min(1, (now - t0) / ms), e = 1 - Math.pow(1 - p, 3);
      const v = from + (target - from) * e;
      el.textContent = p < 1 ? (sep ? Math.round(v).toLocaleString() : v.toFixed(dec)) : to;
      if (p < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }
  const num = s => { const v = parseFloat(String(s).replace(/,/g, "")); return Number.isFinite(v) ? v : null; };

  // ---------- confetti ----------
  function confetti(n = 140) {
    if (reduced()) return;
    const c = document.createElement("canvas"); c.id = "confetti"; document.body.appendChild(c);
    const dpr = devicePixelRatio || 1; c.width = innerWidth * dpr; c.height = innerHeight * dpr;
    const g = c.getContext("2d"); g.scale(dpr, dpr);
    const cols = ["#2f6fde", "#7c3aed", "#1f9d6b", "#e0742b", "#d4436b", "#f2c94c"];
    const P = Array.from({length: n}, () => ({x: innerWidth / 2 + (Math.random() - .5) * 200, y: innerHeight * .35, vx: (Math.random() - .5) * 14, vy: -Math.random() * 13 - 4,
      r: Math.random() * 6 + 4, a: Math.random() * 6, va: (Math.random() - .5) * .3, c: cols[(Math.random() * cols.length) | 0]}));
    const t0 = performance.now();
    (function f(now) {
      g.clearRect(0, 0, innerWidth, innerHeight);
      P.forEach(p => { p.vy += .32; p.vx *= .99; p.x += p.vx; p.y += p.vy; p.a += p.va;
        g.save(); g.translate(p.x, p.y); g.rotate(p.a); g.fillStyle = p.c; g.fillRect(-p.r / 2, -p.r / 4, p.r, p.r / 2); g.restore(); });
      if (now - t0 < 3200) requestAnimationFrame(f); else c.remove();
    })(t0);
  }

  // ---------- small ambient network (login page) ----------
  function ambient(canvas) {
    if (reduced() || !canvas) return;
    const g = canvas.getContext("2d"); let W, H, pts;
    const size = () => { const dpr = devicePixelRatio || 1; W = canvas.clientWidth; H = canvas.clientHeight; canvas.width = W * dpr; canvas.height = H * dpr; g.setTransform(dpr, 0, 0, dpr, 0, 0);
      pts = Array.from({length: Math.round(W * H / 9000)}, () => ({x: Math.random() * W, y: Math.random() * H, vx: (Math.random() - .5) * .35, vy: (Math.random() - .5) * .35})); };
    size(); addEventListener("resize", size);
    (function f() {
      if (!canvas.isConnected || canvas.offsetParent === null) { requestAnimationFrame(f); return; }
      g.clearRect(0, 0, W, H);
      for (const p of pts) { p.x += p.vx; p.y += p.vy; if (p.x < 0 || p.x > W) p.vx *= -1; if (p.y < 0 || p.y > H) p.vy *= -1; }
      for (let i = 0; i < pts.length; i++) for (let j = i + 1; j < pts.length; j++) {
        const a = pts[i], b = pts[j], d = Math.hypot(a.x - b.x, a.y - b.y);
        if (d < 120) { g.strokeStyle = `rgba(130,170,255,${(1 - d / 120) * .35})`; g.beginPath(); g.moveTo(a.x, a.y); g.lineTo(b.x, b.y); g.stroke(); }
      }
      g.fillStyle = "rgba(170,200,255,.8)"; for (const p of pts) { g.beginPath(); g.arc(p.x, p.y, 1.6, 0, 7); g.fill(); }
      requestAnimationFrame(f);
    })();
  }

  // ---------- live federation network ----------
  // Host in the centre, domains on a ring, companies around their domain. Ambient traffic flows all the time;
  // real events (downloads, uploads, merges, gate rejections) fire visible packets and pulses.
  const COLORS = ["#4f8cff", "#ff8a3d", "#2fd08a", "#b46cff", "#ff5c8a", "#4cc9e6", "#c8cf43", "#8a7bff"];
  function NetViz() {
    const canvas = document.createElement("canvas");
    const g = canvas.getContext("2d");
    let W = 0, H = 0, data = null, nodes = {}, links = [], particles = [], rings = [], t = 0, running = false;

    function layout() {
      const dpr = devicePixelRatio || 1;
      W = canvas.clientWidth || 800; H = canvas.clientHeight || 380;
      canvas.width = W * dpr; canvas.height = H * dpr; g.setTransform(dpr, 0, 0, dpr, 0, 0);
      if (!data) return;
      const old = nodes; nodes = {}; links = [];
      const top = 58, cx = W / 2, cy = top + (H - top) / 2, doms = Object.keys(data.domains);
      const Ry = (H - top) / 2 - 80, Rx = Math.min(W * .3, Ry * 2.4), R2 = 66;
      nodes.host = {x: cx, y: cy, r: 26, kind: "host", label: "Host", col: "#ffffff"};
      doms.forEach((d, i) => {
        const a = -Math.PI / 2 + i * 2 * Math.PI / doms.length, x = cx + Math.cos(a) * Rx, y = cy + Math.sin(a) * Ry;
        const dm = data.domains[d];
        nodes["d:" + d] = {x, y, r: 15, kind: "domain", label: dm.title.split("/")[0].trim(), sub: `round ${dm.round}`, col: COLORS[i % 8], a, pending: dm.pending, need: dm.cfg.min_clients};
        links.push({a: "host", b: "d:" + d, col: COLORS[i % 8]});
        const cs = data.companies.filter(c => c.domain === d);
        cs.forEach((c, k) => {
          const spread = Math.min(2.2, .7 * cs.length), ca = a + (cs.length > 1 ? (k / (cs.length - 1) - .5) * spread : 0);
          nodes["c:" + c.company_id] = {x: x + Math.cos(ca) * R2 * 1.25, y: y + Math.sin(ca) * R2 * .62, r: 7, kind: "company", label: c.name, col: COLORS[i % 8],
            pending: !!c.pending, disabled: !!c.disabled, active: !!c.last_login, dom: d, syn: !!c.synthetic};
          links.push({a: "d:" + d, b: "c:" + c.company_id, col: COLORS[i % 8]});
        });
      });
      for (const k in nodes) if (old[k]) { nodes[k].glow = old[k].glow || 0; }
    }
    function update(ov) { data = ov; layout(); }
    function send(from, to, col, size = 4.5, speed = .012, trail = true) {
      const a = nodes[from], b = nodes[to]; if (!a || !b) return;
      particles.push({a, b, p: 0, col, size, speed, trail});
    }
    function pulse(id, col, big = 1) { const n = nodes[id]; if (n) { rings.push({n, r: n.r, col, life: 1, big}); n.glow = 1; } }
    function path(src, dst, col, size, speed) { // multi-hop: company -> domain -> host or reverse
      if (src.startsWith("c:") && dst === "host") { const d = "d:" + nodes[src]?.dom; send(src, d, col, size, speed); setTimeout(() => send(d, "host", col, size, speed), 900); }
      else if (src === "host" && dst.startsWith("c:")) { const d = "d:" + nodes[dst]?.dom; send("host", d, col, size, speed); setTimeout(() => send(d, dst, col, size, speed), 900); }
      else send(src, dst, col, size, speed);
    }
    // react to a host event {kind, domain, company}
    function event(e) {
      const c = e.company ? "c:" + e.company : null, d = e.domain ? "d:" + e.domain : null;
      if (e.kind === "update" && c) { pulse(c, "#ff8a3d"); path(c, "host", "#ffb067", 6, .014); }
      else if (e.kind === "download" && c) { path("host", c, "#6fb2ff", 5.5, .014); }
      else if (e.kind === "login" && c) pulse(c, "#9fb7ff");
      else if (e.kind === "aggregate" && d) { pulse("host", "#2fd08a", 1.6); setTimeout(() => { pulse(d, "#2fd08a", 1.8);
        links.filter(l => l.a === d).forEach((l, i) => setTimeout(() => send(d, l.b, "#5cf0a8", 5, .02), i * 120)); }, 500); }
      else if (e.kind === "gate" && d) { pulse("host", "#ff5c5c", 1.6); pulse(d, "#ff5c5c", 1.4); }
      else if (e.kind === "register" && c) pulse(c, "#ffffff", 1.4);
    }
    function ambientTraffic() {
      if (!links.length) return;
      if (Math.random() < .09) { const l = links[(Math.random() * links.length) | 0]; const up = Math.random() < .5;
        send(up ? l.b : l.a, up ? l.a : l.b, l.col, 2.2, .006 + Math.random() * .006, false); }
    }
    function draw() {
      if (!running) return;
      if (!canvas.isConnected) { running = false; return; }
      if (canvas.clientWidth !== W) layout();
      t += 1; g.clearRect(0, 0, W, H);
      // links
      for (const l of links) {
        const a = nodes[l.a], b = nodes[l.b]; if (!a || !b) continue;
        const grd = g.createLinearGradient(a.x, a.y, b.x, b.y); grd.addColorStop(0, l.col + "55"); grd.addColorStop(1, l.col + "22");
        g.strokeStyle = grd; g.lineWidth = l.a === "host" ? 2 : 1.2; g.setLineDash(l.a === "host" ? [] : [3, 4]); g.lineDashOffset = -t * .3;
        g.beginPath(); g.moveTo(a.x, a.y); g.lineTo(b.x, b.y); g.stroke();
      }
      g.setLineDash([]);
      // orbit ring around host
      g.strokeStyle = "rgba(120,160,255,.10)"; g.lineWidth = 1;
      if (nodes.host) { g.save(); g.translate(nodes.host.x, nodes.host.y); g.rotate(t * .004); g.setLineDash([2, 10]); g.beginPath(); g.arc(0, 0, 46, 0, 7); g.stroke(); g.rotate(-t * .009); g.beginPath(); g.arc(0, 0, 62, 0, 7); g.stroke(); g.restore(); g.setLineDash([]); }
      // particles
      particles = particles.filter(p => p.p < 1);
      for (const p of particles) {
        p.p = Math.min(1, p.p + p.speed);
        const e = p.p < .5 ? 2 * p.p * p.p : 1 - Math.pow(-2 * p.p + 2, 2) / 2;
        const x = p.a.x + (p.b.x - p.a.x) * e, y = p.a.y + (p.b.y - p.a.y) * e;
        if (p.trail) for (let k = 1; k <= 6; k++) { const q = Math.max(0, e - k * .025); const tx = p.a.x + (p.b.x - p.a.x) * q, ty = p.a.y + (p.b.y - p.a.y) * q;
          g.fillStyle = p.col + Math.round((1 - k / 7) * 120).toString(16).padStart(2, "0"); g.beginPath(); g.arc(tx, ty, p.size * (1 - k / 8), 0, 7); g.fill(); }
        g.shadowColor = p.col; g.shadowBlur = p.trail ? 16 : 6; g.fillStyle = p.col; g.beginPath(); g.arc(x, y, p.size, 0, 7); g.fill(); g.shadowBlur = 0;
        if (p.p >= 1 && p.trail) { p.b.glow = 1; rings.push({n: p.b, r: p.b.r, col: p.col, life: .7, big: .7}); }
      }
      // rings
      rings = rings.filter(r => r.life > 0);
      for (const r of rings) { r.life -= .018; r.r += 1.1 * r.big; g.strokeStyle = r.col + Math.round(Math.max(0, r.life) * 200).toString(16).padStart(2, "0"); g.lineWidth = 2.5; g.beginPath(); g.arc(r.n.x, r.n.y, r.r, 0, 7); g.stroke(); }
      // nodes
      for (const k in nodes) {
        const n = nodes[k]; n.glow = Math.max(0, (n.glow || 0) - .02);
        const breathe = n.kind === "host" ? Math.sin(t * .05) * 2 : 0;
        if (n.kind === "host") {
          const grd = g.createRadialGradient(n.x, n.y, 4, n.x, n.y, n.r * 2.6); grd.addColorStop(0, "rgba(120,170,255,.45)"); grd.addColorStop(1, "rgba(120,170,255,0)");
          g.fillStyle = grd; g.beginPath(); g.arc(n.x, n.y, n.r * 2.6 + breathe, 0, 7); g.fill();
          const body = g.createLinearGradient(n.x - n.r, n.y - n.r, n.x + n.r, n.y + n.r); body.addColorStop(0, "#3b82f6"); body.addColorStop(1, "#7c3aed");
          g.fillStyle = body; g.beginPath(); g.arc(n.x, n.y, n.r + breathe * .4, 0, 7); g.fill();
          g.fillStyle = "#fff"; g.font = "600 15px system-ui"; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText("◆", n.x, n.y + 1);
          g.font = "600 12px system-ui"; g.fillStyle = "#dbe6ff"; g.fillText("Host · FedAvg + gate", n.x, n.y + n.r + 16);
          continue;
        }
        if (n.glow > 0) { g.shadowColor = n.col; g.shadowBlur = 24 * n.glow; }
        if (n.kind === "domain") {
          g.fillStyle = "#0e1522"; g.strokeStyle = n.col; g.lineWidth = 2.5; g.beginPath(); g.arc(n.x, n.y, n.r, 0, 7); g.fill(); g.stroke();
          // round progress arc
          const frac = Math.min(1, (n.pending || 0) / Math.max(1, n.need || 1));
          g.shadowBlur = 0; g.strokeStyle = n.col + "33"; g.lineWidth = 3.5; g.beginPath(); g.arc(n.x, n.y, n.r + 6, 0, 7); g.stroke();
          if (frac > 0) { g.strokeStyle = n.col; g.beginPath(); g.arc(n.x, n.y, n.r + 6, -Math.PI / 2, -Math.PI / 2 + frac * 2 * Math.PI); g.stroke(); }
          g.fillStyle = n.col; g.beginPath(); g.arc(n.x, n.y, 5 + Math.sin(t * .06 + n.a) * 1.2, 0, 7); g.fill();
          const below = Math.sin(n.a) < .5;
          g.textAlign = "center"; g.fillStyle = "#e9efff"; g.font = "600 12.5px system-ui";
          const ly = below ? n.y + n.r + 22 : n.y - n.r - 26;
          const lx = n.x - Math.cos(n.a) * 46;
          g.fillText(n.label, lx, ly); g.fillStyle = "#8ea0bd"; g.font = "11px system-ui"; g.fillText(`${n.sub} · ${n.pending}/${n.need} updates`, lx, ly + 14);
        } else {
          const col = n.disabled ? "#5b6476" : n.col;
          g.fillStyle = n.pending ? col : "#0e1522"; g.strokeStyle = col; g.lineWidth = 2; g.setLineDash(n.syn ? [2, 2] : []);
          g.beginPath(); if (n.syn) g.rect(n.x - n.r, n.y - n.r, n.r * 2, n.r * 2); else g.arc(n.x, n.y, n.r, 0, 7); g.fill(); g.stroke(); g.setLineDash([]);
          g.shadowBlur = 0;
          if (n.pending) { g.strokeStyle = col + "66"; g.lineWidth = 1.5; g.beginPath(); g.arc(n.x, n.y, n.r + 4 + Math.sin(t * .1) * 2, 0, 7); g.stroke(); }
          g.fillStyle = "#b8c5da"; g.font = "10.5px system-ui"; g.textAlign = "center";
          const dx = n.x - (nodes["d:" + n.dom] || n).x, dy = n.y - (nodes["d:" + n.dom] || n).y, m = Math.hypot(dx, dy) || 1;
          g.fillText(n.label.length > 16 ? n.label.slice(0, 15) + "…" : n.label, n.x + dx / m * 16, n.y + dy / m * 16 + 4);
        }
        g.shadowBlur = 0;
      }
      if (!reduced()) ambientTraffic();
      requestAnimationFrame(draw);
    }
    function mount(slot) {
      slot.appendChild(canvas); layout();
      if (!running) { running = true; requestAnimationFrame(draw); }
    }
    addEventListener("resize", () => { if (canvas.isConnected) layout(); });
    return {canvas, update, mount, event};
  }

  return {toast, countUp, num, confetti, ambient, NetViz, reduced};
})();
