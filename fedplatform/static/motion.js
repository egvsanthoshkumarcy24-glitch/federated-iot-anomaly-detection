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
    const cols = ["#6ea72e", "#8cc444", "#e5833a", "#f3a35c", "#3d7ea6", "#ece35a"];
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
        if (d < 120) { g.strokeStyle = `rgba(150,200,110,${(1 - d / 120) * .35})`; g.beginPath(); g.moveTo(a.x, a.y); g.lineTo(b.x, b.y); g.stroke(); }
      }
      g.fillStyle = "rgba(190,225,150,.8)"; for (const p of pts) { g.beginPath(); g.arc(p.x, p.y, 1.6, 0, 7); g.fill(); }
      requestAnimationFrame(f);
    })();
  }

  // ---------- live federation network ----------
  // Companies (grouped by domain) -> host -> global models, drawn as cards joined by curves. Real events (uploads,
  // downloads, merges, gate rejections) send a dot along the matching curve and flash the card it reaches.
  const COL = {update: "#e5833a", download: "#3d7ea6", merge: "#6ea72e", reject: "#d9503c"};
  function FedMap() {
    let root = null;
    const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
    const short = t => String(t).split("/")[0].trim();
    const plain = n => String(n).replace(/\s*\(synthetic\)\s*$/i, "");
    function render(slot, ov, fresh) {
      root = slot; root.classList.toggle("still", !fresh);
      const doms = Object.entries(ov.domains), I = Theme.icons, t = ov.totals;
      const left = doms.map(([d, x]) => {
        const cs = ov.companies.filter(c => c.domain === d), full = x.pending >= x.cfg.min_clients;
        const chips = cs.map(c => `<span class="co ${c.disabled ? "off" : c.pending ? "sent" : ""}" data-company="${esc(c.company_id)}" title="${esc(c.name)}: ${c.disabled ? "account disabled" : c.pending ? "update sent this round" : "no update yet this round"}">${esc(plain(c.name))}</span>`).join("");
        return `<article class="fd-node" data-node="in-${d}"><a class="fd-head" href="#/domain/${d}"><span class="fd-icon">${I.node || ""}</span><strong>${esc(short(x.title))}</strong>
          <span class="tag ${x.pending ? "ok" : ""}">${cs.length ? `${x.pending}/${x.cfg.min_clients} sent` : "no companies"}</span></a>
          <div class="fd-chips">${chips || '<span class="co off">waiting for companies to join</span>'}</div></article>`; }).join("");
      const host = Theme.server("Federation host", "Merge, check, publish", [["Companies", t.companies], ["Rounds", t.rounds],
        ["Updates", t.updates], ["Waiting", t.pending]], "Sees weight updates only, never company data");
      const right = doms.map(([d, x]) => {
        const auc = [...(x.validation_trend || [])].reverse().find(v => v != null), g = x.last_gate;
        const [tag, cls] = !g ? ["base model", ""] : g.accepted ? ["published", "ok"] : ["kept previous", "warn"];
        return `<article class="fd-node" data-node="out-${d}"><a class="fd-head" href="#/domain/${d}/gate"><span class="fd-icon">${I.model || ""}</span><strong>${esc(short(x.title))}</strong>
          <span class="tag ${cls}">${tag}</span></a><div class="fd-chips"><span>Round ${x.round}</span><span>${auc == null ? "not checked yet" : "AUC " + auc.toFixed(3)}</span></div></article>`; }).join("");
      const mid = Math.floor((doms.length - 1) / 2);
      Theme.topology(root, [{title: "Companies train locally", html: left}, {title: "Host merges", html: host}, {title: "Shared models", html: right}], [
        ...doms.map(([d, x], i) => ({from: "in-" + d, to: "server", tone: x.pending ? "accent" : "muted", label: i === mid ? "Updates" : ""})),
        ...doms.map(([d, x], i) => ({from: "server", to: "out-" + d, tone: x.round ? "accent" : "muted", label: i === mid ? "Model" : ""}))]);
    }
    function flash(sel, col) {
      const el = root && root.querySelector(sel); if (!el) return;
      el.style.setProperty("--flash", col); el.classList.remove("flash"); void el.offsetWidth; el.classList.add("flash");
    }
    function travel(edge, col, back, done) {
      const path = root && root.isConnected && root.querySelector(`path[data-edge="${edge}"]`);
      if (!path || reduced()) { if (done) done(); return; }
      const dot = document.createElementNS("http://www.w3.org/2000/svg", "circle"), len = path.getTotalLength(), t0 = performance.now(), ms = 1100;
      dot.setAttribute("r", 5); dot.setAttribute("fill", col); dot.setAttribute("stroke", "#fff"); dot.setAttribute("stroke-width", 2);
      path.parentNode.appendChild(dot);
      (function step(now) {
        if (!path.isConnected) return;               // the page was redrawn meanwhile
        const p = Math.max(0, Math.min(1, (now - t0) / ms)), e = p < .5 ? 2 * p * p : 1 - Math.pow(-2 * p + 2, 2) / 2;
        const q = path.getPointAtLength(len * (back ? 1 - e : e)); dot.setAttribute("cx", q.x); dot.setAttribute("cy", q.y);
        if (p < 1) requestAnimationFrame(step); else { dot.remove(); if (done) done(); }
      })(t0);
    }
    function event(e) {
      if (!root || !root.isConnected || !e.domain) return;
      const co = e.company ? `[data-company="${CSS.escape(e.company)}"]` : null, inE = `in-${e.domain}>server`, outE = `server>out-${e.domain}`, out = `[data-node="out-${e.domain}"]`;
      if (e.kind === "update" && co) { flash(co, COL.update); travel(inE, COL.update, false, () => flash('[data-node="server"]', COL.update)); }
      else if (e.kind === "download" && co) travel(inE, COL.download, true, () => flash(co, COL.download));
      else if (e.kind === "login" && co) flash(co, COL.download);
      else if (e.kind === "aggregate") travel(outE, COL.merge, false, () => flash(out, COL.merge));
      else if (e.kind === "gate") travel(outE, COL.reject, false, () => flash(out, COL.reject));
    }
    return {render, event};
  }

  return {toast, countUp, num, confetti, ambient, FedMap, reduced};
})();
