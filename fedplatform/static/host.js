// Host console: overview, per-domain analytics (tabs), per-company analytics, company management, activity.
const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const f3 = v => v == null || Number.isNaN(v) ? "–" : Number(v).toFixed(3);
const f2 = v => v == null || Number.isNaN(v) ? "–" : Number(v).toFixed(2);
const fint = v => v == null ? "–" : Number(v).toLocaleString();
const PALETTE = Theme.PALETTE;   // live-demo palette (theme.js)
const EVAL_COLS = ["random init", "base zero-shot", "local only", "base + 1 round", "federated"];
const TABS = [["overview", "Overview"], ["rounds", "Rounds & updates"], ["gate", "Validation gate"], ["companies", "Companies"], ["model", "Base model"], ["activity", "Activity"]];
let TOKEN = sessionStorage.getItem("hostToken");
let charts = [], timer = null, lastSig = null, OV = null, showSettings = false;
let FRESH = true, lastHash = null, seenEv = null;
const seenRes = new Set();
const NET = Motion.FedMap();
const evKey = e => e.time + "|" + e.kind + "|" + e.msg;

// ---------- plumbing ----------
// FastAPI errors: `detail` is a string, or a list of validation errors ({loc, msg}) for 422 responses.
const errText = (j, fallback) => { const d = j && j.detail; if (!d) return fallback; if (typeof d === "string") return d;
  if (Array.isArray(d)) return d.map(e => { const f = Array.isArray(e.loc) ? e.loc[e.loc.length - 1] : ""; return f && f !== "body" ? `${String(f).replace(/_/g, " ")}: ${e.msg}` : e.msg; }).join(" · ");
  return fallback; };
async function api(path, opts = {}) {
  const r = await fetch(path, {...opts, headers: {"content-type": "application/json", "Authorization": "Bearer " + TOKEN, ...(opts.headers || {})}});
  if (r.status === 401) { logout(); throw new Error("Your session ended. Please sign in again."); }
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(errText(j, r.statusText || "request failed"));
  return j;
}
function logout() {
  Tour.end(); sessionStorage.removeItem("hostToken"); TOKEN = null; clearInterval(timer);
  $("app").style.display = "none"; $("login").style.display = ""; loginPage();
}
async function loginPage() {
  try {
    const p = await (await fetch("/api/public/ping")).json();
    $("loginDoms").innerHTML = Object.values(p.titles || {}).map(t => `<span>${esc(t.split("/")[0].trim())}</span>`).join("") +
      (p.companies != null ? `<span>${p.companies} companies registered</span>` : "");
  } catch (e) { /* host unreachable: leave the list empty */ }
}
$("loginForm").onsubmit = async ev => {
  ev.preventDefault();
  const say = (t, k = "err") => { $("loginMsg").innerHTML = t ? `<div class="msg ${k}">${t}</div>` : ""; };
  $("loginBtn").disabled = true; say("");
  try {
    const r = await fetch("/api/auth/login", {method: "POST", headers: {"content-type": "application/json"}, body: JSON.stringify({account: $("acc").value, password: $("pw").value})});
    const j = await r.json(); if (!r.ok) throw new Error(errText(j, "sign-in failed"));
    $("pw").value = "";
    if (j.role === "admin") { TOKEN = j.token; sessionStorage.setItem("hostToken", TOKEN); start(); }
    else if (j.redirect) {
      say(`Opening the portal of <b>${esc(j.name)}</b>…`, "info");
      const up = await fetch(j.redirect.split("#")[0], {mode: "no-cors", signal: AbortSignal.timeout(4000)}).then(() => true, () => false);
      if (up) location.href = j.redirect;
      else say(`The portal of <b>${esc(j.name)}</b> is not running. Start it on the company's machine, then sign in again:<br><code>python run.py company ${esc(j.company_id)}</code>`, "warn");
    }
    else say(`Hello <b>${esc(j.name)}</b>. Your data stays on your own machine, so your dashboard runs there too. Start your company app and sign in on the address it prints.`, "info");
  } catch (e) { say(esc(e.message)); }
  $("loginBtn").disabled = false;
};

function destroyCharts() { charts.forEach(c => c.destroy()); charts = []; }
function chart(id, cfg) {
  const own = cfg.data.datasets.filter(d => !d.noEndMarker);
  if ($(id) && own.length && own.every(d => d.data.every(v => v == null))) { $(id).parentElement.outerHTML = '<div class="empty">nothing to show: with secure aggregation the host sees only totals</div>'; return; }
  const el = $(id); if (!el) return;
  cfg.options = Object.assign({responsive: true, maintainAspectRatio: false, animation: FRESH ? {duration: 900, easing: "easeOutQuart"} : false,
    plugins: {legend: {labels: {boxWidth: 12, font: {size: 11}}}}, interaction: {mode: "nearest", intersect: false}}, cfg.options || {});
  if (cfg.data.labels && cfg.data.labels.length === 1) {       // a single round: centre the point instead of drawing it on the axis
    const sc = cfg.options.scales = {...(cfg.options.scales || {})}; if (cfg.type === "line") sc.x = {...(sc.x || {}), offset: true};
  }
  charts.push(new Chart(el, cfg));
}
const lineDS = (label, data, i, extra = {}) => ({label, data, borderColor: PALETTE[i % 8], backgroundColor: PALETTE[i % 8] + "1f", tension: .35, pointRadius: 0, pointHoverRadius: 5, spanGaps: true, ...extra});
const heat = (v, lo = 0, hi = 1) => { if (v == null) return "#f3f4f6"; const t = Math.max(0, Math.min(1, (v - lo) / (hi - lo))); return `hsl(${Math.round(t * 130)},60%,${88 - t * 30}%)`; };
const flagPills = fl => (fl || []).map(f => `<span class="pill ${f === "clipped" ? "warn" : "bad"}">${esc(f)}</span>`).join(" ");
const kpis = (items, cls = "g6") => `<div class="grid ${cls} mb">${items.map(([l, v, d]) => `<div class="card kpi"><div class="v">${v}</div><div class="l">${l}</div>${d ? `<div class="d">${d}</div>` : ""}</div>`).join("")}</div>`;
const card = (title, body, desc = "", extra = "") => `<div class="card ${extra}"><h2>${title}</h2>${desc ? `<div class="desc">${desc}</div>` : ""}${body}</div>`;
const chartBox = (id, cls = "") => `<div class="chart ${cls}"><canvas id="${id}"></canvas></div>`;
const short = t => esc(String(t).split("/")[0].trim());
const delta = (a, b) => a == null || b == null ? "" : `<span class="${b - a >= 0 ? "up" : "down"}">${b - a >= 0 ? "+" : ""}${(b - a).toFixed(3)}</span>`;

function feed(ev) {
  const icon = {login: "🔑", download: "⬇", update: "⬆", aggregate: "Σ", register: "＋", domain: "◆", config: "⚙", account: "⚑", gate: "⛔"};
  return ev.length ? ev.map(e => `<div data-k="${esc(evKey(e))}"><span class="t">${esc(e.time)}</span><span class="i">${icon[e.kind] || "•"}</span><span>${esc(e.msg)}</span></div>`).join("") : '<div class="empty">no activity yet</div>';
}
function statusPill(c) {
  if (c.disabled) return '<span class="pill bad">disabled</span>';
  if (c.pending) return '<span class="pill info">submitted this round</span>';
  if (c.last_login) return '<span class="pill ok">active</span>';
  return '<span class="pill">never signed in</span>';
}
const plain = n => String(n).replace(/\s*\(synthetic\)\s*$/i, "");      // the label next to the name already says it
const synPill = c => c && c.synthetic ? ' <span class="pill warn" title="demo site that trains on generated data">synthetic</span>' : "";
function trainResults(list) {
  if (!list || !list.length) return '<div class="empty">No updates yet. Results appear here as soon as a company uploads.</div>';
  const bar = v => `<div class="aucbar"><div style="width:${v == null ? 0 : Math.max(2, Math.min(100, (v - .5) * 200))}%"></div></div>`;
  return `<div class="results">${list.map(u => { const g = u.before != null && u.after != null ? u.after - u.before : null;
    return `<div class="res" data-k="${esc(u.company_id + u.time)}"><div class="who"><a href="#/company/${encodeURIComponent(u.company_id)}"><b>${esc(plain(u.company))}</b></a>${u.data_source === "synthetic" ? ' <span class="pill warn">synthetic</span>' : ""}
      <div class="small muted">${esc(OV.domains[u.domain] ? short(OV.domains[u.domain].title) : u.domain)} · round ${u.round} · ${fint(u.n_samples)} rows · ${esc(String(u.time).slice(11))}</div></div>
      <div class="ab"><div class="small muted">received ${f3(u.before)}</div>${bar(u.before)}<div class="small">after local training <b>${f3(u.after)}</b></div>${bar(u.after)}</div>
      <div class="gain ${g == null ? "" : g >= 0 ? "up" : "down"}">${g == null ? "–" : (g >= 0 ? "+" : "") + g.toFixed(3)}<div class="small muted">${esc(u.status)}</div></div></div>`; }).join("")}</div>`;
}
function companyTable(rows, withDomain) {
  if (!rows.length) return `<div class="empty">No companies registered yet. Go to <a href="#/companies">Companies</a>.</div>`;
  return `<table><tr><th>company</th>${withDomain ? "<th>domain</th>" : ""}<th>status</th><th class="num">updates</th><th class="num">rows</th><th class="num">last local AUC</th><th>last seen</th></tr>
  ${rows.map(c => `<tr><td><a href="#/company/${encodeURIComponent(c.company_id)}"><b>${esc(plain(c.name))}</b></a>${synPill(c)}<div class="muted mono">${esc(c.company_id)}</div></td>
   ${withDomain ? `<td><a href="#/domain/${c.domain}">${esc(OV && OV.domains[c.domain] ? short(OV.domains[c.domain].title) : c.domain)}</a></td>` : ""}
   <td>${statusPill(c)} ${c.flags ? `<span class="pill bad">${c.flags} flagged</span>` : ""}</td>
   <td class="num">${c.updates}</td><td class="num">${fint(c.rows_contributed)}</td><td class="num">${f3(c.last_auc_after)}</td><td class="muted small">${esc(c.last_seen || "–")}</td></tr>`).join("")}</table>`;
}
function gatePill(g) {
  if (g && g.excluded) return `<span class="pill warn" title="${esc(g.reason)}">published without 1 update</span>`;
  if (!g) return '<span class="muted">–</span>';
  const auc = (g.candidate || {}).auc ?? g.auc;
  const a = auc != null ? ` ${f3(auc)}` : "";
  if (!g.accepted) return `<span class="pill bad" title="${esc(g.reason || "")}">rejected${a}</span>`;
  if (auc == null) return `<span class="pill" title="${esc(g.reason || "")}">unchecked</span>`;
  return `<span class="pill ${g.enabled ? "ok" : ""}" title="${esc(g.reason || "")}">${g.enabled ? "passed" : "gate off"}${a}</span>`;
}

// ---------- sidebar + routing ----------
function sidebar() {
  const h = location.hash || "#/";
  const a = (href, ic, txt, extra = "", match = null) => `<a href="${href}" class="${(match ? h.startsWith(match) : h === href) ? "active" : ""}"><span class="ic">${ic}</span><span class="nav-t">${txt}</span>${extra}</a>`;
  const dot = x => x.last_gate && !x.last_gate.accepted ? "bad" : x.pending ? "wait" : x.round ? "ok" : "";
  $("side").innerHTML = `<div class="brand"><img class="logo" src="/demo-ui/assets/logo.svg" alt=""><div>Federated Host<small>platform owner</small></div></div>
    ${a("#/", "▦", "Overview")}${a("#/companies", "◎", "Companies", `<span class="badge">${OV.totals.companies}</span>`)}${a("#/activity", "≡", "Activity log")}
    <div class="sec">Domains</div>
    ${Object.entries(OV.domains).map(([d, x]) => a("#/domain/" + d, `<span class="dot ${dot(x)}"></span>`, short(x.title), `<span class="badge">r${x.round}</span>`, "#/domain/" + d)).join("")}
    <div class="sec">Session</div><a href="#" onclick="guide(true);return false"><span class="ic">?</span><span class="nav-t">Guide</span></a><a href="#" onclick="logout();return false"><span class="ic">⎋</span>Sign out</a>
    <div class="foot"><span class="dotlive"></span> live · refreshes every 3 s<br>host stores weights and update metadata only</div>`;
}
function route() {
  const parts = (location.hash || "#/").slice(2).split("/").map(decodeURIComponent);
  return {page: parts[0] || "overview", id: parts[1], tab: parts[2]};
}
async function render(force = false) {
  const r = route();
  try {
    OV = await api("/api/admin/overview");
    let data = null;
    if (r.page === "domain") data = await api("/api/admin/domains/" + encodeURIComponent(r.id));
    else if (r.page === "company") data = await api("/api/admin/companies/" + encodeURIComponent(r.id));
    const sig = location.hash + "|" + JSON.stringify([OV, data]) + "|" + showSettings;
    if (!force && sig === lastSig) return;                       // nothing changed: no flicker, keep scroll
    const editing = document.activeElement && ["INPUT", "SELECT"].includes(document.activeElement.tagName) && $("main").contains(document.activeElement);
    if (!force && editing) return;                                // don't wipe a field being edited
    lastSig = sig;
    FRESH = force || location.hash !== lastHash; lastHash = location.hash;
    const oldK = {}; document.querySelectorAll("#main .kpi").forEach(k => oldK[k.querySelector(".l").textContent] = Motion.num(k.querySelector(".v").textContent));
    const newEv = trackEvents();
    const scroll = window.scrollY;
    sidebar();
    destroyCharts();
    if (r.page === "domain") renderDomain(r.id, r.tab || "overview", data);
    else if (r.page === "company") renderCompany(r.id, data);
    else if (r.page === "companies") renderCompanies();
    else if (r.page === "activity") renderActivity();
    else renderOverview();
    afterRender(oldK, newEv, scroll);
  } catch (e) { if (TOKEN) $("main").innerHTML = `<div class="msg err">${esc(e.message)}</div>`; }
}

// ---------- motion glue ----------
const EV_TOAST = {update: ["⬆", "info"], aggregate: ["Σ", "ok"], gate: ["⛔", "bad"], download: ["⬇", ""], login: ["🔑", ""], register: ["＋", "ok"], config: ["⚙", "warn"], account: ["⚑", "warn"]};
function trackEvents() {
  const evs = OV.events || [], fresh = [];
  if (seenEv) for (const e of evs) if (!seenEv.has(evKey(e))) fresh.push(e);
  seenEv = new Set(evs.map(evKey));
  fresh.reverse().forEach((e, i) => setTimeout(() => {
    NET.event(e);
    const [ic, k] = EV_TOAST[e.kind] || ["•", ""];
    if (e.kind !== "login" && e.kind !== "download") Motion.toast(esc(e.msg), k, ic, esc(e.time));
  }, i * 450));
  return new Set(fresh.map(evKey));
}
function afterRender(oldK, newEv, scroll) {
  const m = $("main");
  m.classList.remove("enter");
  if (FRESH) { void m.offsetWidth; m.classList.add("enter"); }
  else window.scrollTo(0, scroll);
  let i = 0; m.querySelectorAll(".top,.crumbs,.tabs,.settings,.note,.kpi,.card").forEach(el => el.style.setProperty("--i", Math.min(i++, 14)));
  m.querySelectorAll(".kpi").forEach(k => {
    const l = k.querySelector(".l").textContent, v = k.querySelector(".v"), now = v.textContent, from = FRESH ? 0 : oldK[l];
    if (from == null || Motion.num(now) == null) return;
    if (!FRESH && from !== Motion.num(now)) { k.classList.add("changed"); setTimeout(() => k.classList.remove("changed"), 1600); }
    Motion.countUp(v, from, now, FRESH ? 1100 : 800);
  });
  if (!FRESH) m.querySelectorAll(".res[data-k]").forEach(d => { if (!seenRes.has(d.dataset.k)) d.classList.add("new"); });
  m.querySelectorAll(".res[data-k]").forEach(d => seenRes.add(d.dataset.k));
  if (FRESH || true) m.querySelectorAll(".aucbar>div").forEach(b => { if (!FRESH && b.closest(".res:not(.new)")) return; const w = b.style.width; b.style.width = "0%"; requestAnimationFrame(() => requestAnimationFrame(() => b.style.width = w)); });
  if (!FRESH && newEv.size) m.querySelectorAll(".feed>div[data-k]").forEach(d => { if (newEv.has(d.dataset.k)) d.classList.add("new"); });
  // bars: grow from 0 on open, stripe while a round is filling
  m.querySelectorAll(".bar>div").forEach(b => {
    const w = b.style.width; if (parseFloat(w) > 0 && parseFloat(w) < 100) b.parentElement.classList.add("live");
    if (FRESH) { b.style.width = "0%"; requestAnimationFrame(() => requestAnimationFrame(() => b.style.width = w)); }
  });
  const slot = $("netSlot"); if (slot) NET.render(slot, OV, FRESH);
}

// ---------- FedAvg topology (live-demo component, animated connectors) ----------
function domainTopology(D) {
  const sent = new Set(D.pending.map(p => p.company_id)), I = Theme.icons, M = D.members;
  if (!M.length) { $("topo").innerHTML = '<div class="empty">No companies registered in this domain yet.</div>'; return; }
  const left = M.map((m, i) => { const p = D.pending.find(x => x.company_id === m.company_id);
    return Theme.node(`src-${i}`, I.node, plain(m.name), sent.has(m.company_id) ? "Sent" : m.disabled ? "Disabled" : "Waiting", sent.has(m.company_id) ? "ok" : "",
      p && D.cfg.secure ? [p.sent ? "masked update sent" : "joined, waiting for the group"] : p ? [`${fint(p.n_samples)} rows`, `‖Δ‖ ${f2(p.update_norm)}`, `AUC ${f3((p.metrics_after || {}).auc)}`] : [`${m.updates} update${m.updates === 1 ? "" : "s"} so far`, m.synthetic ? "synthetic" : "real data"]); }).join("");
  const right = M.map((m, i) => Theme.node(`dst-${i}`, I.model, plain(m.name), `R${D.round}`, "ok", [`Global model, round ${D.round}`])).join("");
  const last = D.history[D.history.length - 1];
  const center = Theme.server("Host · FedAvg + gate", `Collecting round ${D.round}`, [["Updates in", `${D.pending.length} / ${D.cfg.min_clients}`],
    ["Gate", D.cfg.gate ? "on" : "off"], ["Best val. AUC", f3(D.validation_best)], ["Last step", last ? f3(last.global_step_norm) : "–"]],
    D.cfg.secure ? "Secure sum: single updates are masked" : `Row-weighted average, clip limit ${D.cfg.max_update_norm}`);
  const mid = Math.floor(M.length / 2);
  Theme.topology($("topo"), [{title: "Local training", html: left}, {title: "Weighted average", html: center}, {title: "Current global model", html: right}], [
    ...M.map((m, i) => ({from: `src-${i}`, to: "server", tone: sent.has(m.company_id) ? "accent" : "muted", label: i === mid ? "Δ update" : ""})),
    ...M.map((m, i) => ({from: "server", to: `dst-${i}`, tone: m.disabled ? "muted" : "accent", label: i === mid ? `Global R${D.round}` : ""}))]);
}

// ---------- overview ----------
function renderOverview() {
  const t = OV.totals, D = OV.domains;
  $("main").innerHTML = `<div class="top"><div><h1>Federation overview</h1><div class="sub">${Object.keys(D).length} domains · ${t.companies} companies · ${esc(OV.note)}</div></div></div>
  ${kpis([["companies", t.companies, t.synthetic ? `${t.companies - t.synthetic} real data · ${t.synthetic} synthetic` : ""], ["domains", t.domains], ["global rounds", t.rounds], ["updates received", fint(t.updates)], ["rows trained", fint(t.rows)], ["updates waiting", t.pending]])}
  <div class="card mb" id="netCard"><div class="cardhead"><div><h2>Live federation network</h2><div class="desc">Every company trains locally; only weight updates travel to the host</div></div>
    <div class="legend"><span><i style="background:#e5833a"></i>weight update</span><span><i style="background:#3d7ea6"></i>model download</span><span><i style="background:#6ea72e"></i>published</span><span><i style="background:#d9503c"></i>gate rejected</span></div></div>
    <div class="flow-diagram fedmap" id="netSlot"></div></div>
  <div class="grid g4 mb domgrid">${Object.entries(D).map(([d, x]) => {
    const v = x.validation_trend || [], vNow = [...v].reverse().find(a => a != null);
    return `<div class="card domcard lift" onclick="location.hash='#/domain/${d}'">
     <div><div class="t">${short(x.title)}</div><div class="ds">${esc(x.dataset)}</div></div>
     <div class="nums"><div><div class="v">${x.round}</div><div class="l">round</div></div><div><div class="v">${x.members}</div><div class="l">companies</div></div><div><div class="v">${f3(vNow)}</div><div class="l">val. AUC</div></div></div>
     ${v.filter(a => a != null).length > 1 ? chartBox("sp_" + d, "tiny") : `<div class="chart tiny small muted" style="display:flex;align-items:center">trend appears after round 1</div>`}
     <div><div class="row small" style="justify-content:space-between;align-items:center;margin-bottom:5px"><span class="muted">${x.members ? `${x.pending} of ${x.cfg.min_clients} updates` : "no companies yet"}</span><span>${x.last_gate ? gatePill(x.last_gate) : '<span class="pill">no rounds yet</span>'}</span></div>
     <div class="bar"><div style="width:${Math.min(100, 100 * x.pending / Math.max(1, x.cfg.min_clients))}%"></div></div></div>
     <div class="small muted">${x.last_aggregation ? `last merge ${esc(x.last_aggregation)}` : x.init.startsWith("pre") ? "pre-trained base model" : "random start model"}${x.rejected ? ` · <span class="down nowrap">${x.rejected} rejected</span>` : ""}${x.flagged ? ` · <span class="down nowrap">${x.flagged} flagged</span>` : ""}</div></div>`; }).join("")}</div>
  ${card("Latest local training", trainResults(OV.recent_updates), "What each company's local training achieved on its own held-out data (AUC of the global model as received vs after training), reported with its update", "mb")}
  <div class="grid g2 mb">${card("Published model quality by round", chartBox("cVal"), "AUC of each domain's published model on the platform's own labelled validation set (what the validation gate checks)")}
    ${card("Company-reported quality by round", chartBox("cAuc"), "Weighted mean AUC of the global model on each participating company's own held-out data, as reported with the updates")}</div>
  <div class="grid g-wide">${card("Companies", `<div class="tablewrap">${companyTable(OV.companies, true)}</div>`)}${card("Recent activity", `<div class="feed">${feed(OV.events)}</div>`)}</div>`;
  Object.entries(D).forEach(([d, x], i) => {
    const v = x.validation_trend || [];
    chart("sp_" + d, {type: "line", data: {labels: v.map((_, k) => "r" + k), datasets: [lineDS("validation AUC", v, i, {fill: true, noEndMarker: true})]},
      options: {plugins: {legend: {display: false}, tooltip: {enabled: true}}, scales: {x: {display: false}, y: {display: false}}}});
  });
  const maxV = Math.max(1, ...Object.values(D).map(x => (x.validation_trend || []).length));
  chart("cVal", {type: "line", data: {labels: Array.from({length: maxV}, (_, i) => "r" + i), datasets: Object.values(D).map((x, i) => lineDS(short(x.title), x.validation_trend || [], i))},
    options: {scales: {y: {title: {display: true, text: "validation AUC"}}, x: {title: {display: true, text: "published round"}}}}});
  const maxR = Math.max(1, ...Object.values(D).map(x => x.auc_trend.length));
  chart("cAuc", {type: "line", data: {labels: Array.from({length: maxR}, (_, i) => "r" + i), datasets: Object.values(D).map((x, i) => lineDS(short(x.title), x.auc_trend, i))},
    options: {scales: {y: {suggestedMin: .5, suggestedMax: 1, title: {display: true, text: "AUC"}}, x: {title: {display: true, text: "global round evaluated"}}}}});
}

function renderActivity() {
  $("main").innerHTML = `<div class="top"><div><h1>Activity log</h1><div class="sub">Sign-ins, model downloads, updates, aggregations and gate decisions (latest 60)</div></div></div>${card("", `<div class="feed" style="max-height:none">${feed(OV.events)}</div>`)}`;
}

// ---------- domain ----------
function renderDomain(d, tab, D) {
  const H = D.history, info = D.info, last = H[H.length - 1];
  const rejected = H.filter(r => r.gate && !r.gate.accepted).length;
  const valNow = last ? last.published_validation_auc : (D.validation0 || {}).auc;
  const tabs = TABS.map(([k, l]) => {
    const badge = k === "rounds" ? `<span class="badge">${H.length}</span>` : k === "companies" ? `<span class="badge">${D.members.length}</span>` : k === "gate" && rejected ? `<span class="badge bad">${rejected} rejected</span>` : "";
    return `<a href="#/domain/${d}/${k}" class="${tab === k ? "active" : ""}">${l}${badge}</a>`;
  }).join("");
  $("main").innerHTML = `<div class="crumbs"><a href="#/">Overview</a> / Domains</div>
   <div class="top"><div><h1>${esc(info.title)}</h1><div class="sub">${esc(info.summary)}</div>
     <div class="sub small mt" style="margin-top:6px">Dataset: <a href="${esc(info.dataset_url)}" target="_blank" rel="noopener">${esc(info.dataset)}</a> · entity: ${esc(info.entity)} · window: ${esc(info.window)}</div></div>
     <div class="row" style="flex-wrap:nowrap"><button class="ghost" id="setBtn">⚙ Settings</button>${D.cfg.secure ? `<button id="aggBtn" ${D.pending.length ? "" : "disabled"} title="Use this when a company went offline: the others join again by themselves">Restart round without missing companies</button>` : `<button id="aggBtn" ${D.pending.length ? "" : "disabled"} title="Merge the submitted updates now, without waiting for the minimum">Aggregate now (${D.pending.length})</button>`}</div></div>
   ${showSettings ? `<div class="settings"><div class="row">
     <div class="field"><label>min companies per round</label><input id="minc" type="number" min="1" value="${D.cfg.min_clients}" style="width:110px"></div>
     <div class="field"><label>validation gate</label><label class="check"><input id="gateOn" type="checkbox" ${D.cfg.gate ? "checked" : ""} ${D.validation_available ? "" : "disabled"}> publish only models that pass</label></div>
     <div class="field"><label>max validation AUC drop</label><input id="gateTol" type="number" step="0.001" min="0" max="0.5" value="${D.cfg.gate_tolerance}" style="width:110px"></div>
     <div class="field"><label>after a rejection</label><label class="check"><input id="gateRetry" type="checkbox" ${D.cfg.gate_recover ? "checked" : ""} ${D.validation_available ? "" : "disabled"}> retry without one company</label></div>
     <div class="field"><label>size limit (× median, 0 = off)</label><input id="sizeLim" type="number" step="0.5" min="0" value="${D.cfg.size_limit}" style="width:110px"></div>
     <div class="field"><label>secure aggregation</label><label class="check"><input id="secOn" type="checkbox" ${D.cfg.secure ? "checked" : ""}> see only the sum (needs 3 companies; retry and size limit then do not apply)</label></div>
     <div class="field"><label>personalised models</label><label class="check"><input id="persOn" type="checkbox" ${D.cfg.personal ? "checked" : ""}> each company keeps its own decoder</label></div>
     <div class="field"><label>update norm clip</label><input disabled value="${D.cfg.max_update_norm}" style="width:90px"></div>
     <button id="cfgBtn">Save settings</button></div></div>` : ""}
   <div id="domMsg"></div>
   <nav class="tabs">${tabs}</nav>
   <div id="tabBody"></div>`;
  $("setBtn").onclick = () => { showSettings = !showSettings; render(true); };
  $("aggBtn").onclick = async () => { try {
    if (D.cfg.secure) { const q = await api(`/api/admin/domains/${d}/secure/restart`, {method: "POST"}); await render(true); $("domMsg").innerHTML = `<div class="msg ok">Round restarted${q.missing.length ? `. Missing before: ${esc(q.missing.join(", "))}` : ""}</div>`; return; }
    const r = await api(`/api/admin/domains/${d}/aggregate`, {method: "POST"}); await render(true); $("domMsg").innerHTML = `<div class="msg ok">Aggregated round ${r.round}${r.gate && !r.gate.accepted ? " (rejected by the validation gate; previous model kept)" : ""}</div>`; } catch (e) { $("domMsg").innerHTML = `<div class="msg err">${esc(e.message)}</div>`; } };
  if ($("cfgBtn")) $("cfgBtn").onclick = async () => {
    try { await api(`/api/admin/domains/${d}/config`, {method: "POST", body: JSON.stringify({min_clients: +$("minc").value, gate: $("gateOn").checked, gate_tolerance: +$("gateTol").value, personal: $("persOn").checked, secure: $("secOn").checked, gate_recover: $("gateRetry").checked, size_limit: +$("sizeLim").value})});
      showSettings = false; await render(true); $("domMsg").innerHTML = `<div class="msg ok">Settings saved</div>`; } catch (e) { $("domMsg").innerHTML = `<div class="msg err">${esc(e.message)}</div>`; } };
  const body = $("tabBody");
  const names = {}; D.members.forEach(m => names[m.company_id] = plain(m.name)); H.forEach(r => r.clients.forEach(c => names[c.company_id] = plain(c.company)));
  const ids = Object.keys(names);
  const per = (key, sub) => ids.map((id, i) => lineDS(names[id], H.map(r => { const c = r.clients.find(x => x.company_id === id); if (!c) return null; const v = sub ? (c[key] || {})[sub] : c[key]; return v ?? null; }), i));
  const rounds = H.map(r => "r" + r.round);

  if (tab === "overview") {
    const submitted = new Set(D.pending.map(p => p.company_id));
    body.innerHTML = `${kpis([["global round", D.round], ["companies", D.members.length], ["this round", `${D.pending.length} / ${D.cfg.min_clients}`], ["validation AUC (published)", f3(valNow), D.validation0 ? `base ${f3(D.validation0.auc)} ${delta(D.validation0.auc, valNow)}` : ""], ["rows trained (all rounds)", fint(H.reduce((a, r) => a + r.total_samples, 0))], ["rejected rounds", rejected]])}
     <div class="card mb"><div class="row" style="justify-content:space-between;align-items:flex-start"><div><h2>FedAvg topology</h2><div class="desc">Round ${D.round}: companies train locally, the host averages their updates and publishes the next global model</div></div>
       <span class="pill ${D.pending.length ? "warn" : "ok"}">${D.pending.length} / ${D.cfg.min_clients} updates</span></div><div class="flow-diagram" id="topo"></div></div>
     <div class="grid g2 mb">
      ${card(`Round ${D.round} in progress`, `<div class="row small" style="justify-content:space-between;margin-bottom:6px"><span class="muted">${D.pending.length} of ${D.cfg.min_clients} updates received — merged automatically at ${D.cfg.min_clients}</span></div>
        <div class="bar mb"><div style="width:${Math.min(100, 100 * D.pending.length / Math.max(1, D.cfg.min_clients))}%"></div></div>
        ${D.members.length ? D.members.map(m => { const p = D.pending.find(x => x.company_id === m.company_id);
          return `<div class="member"><div class="nm"><a href="#/company/${encodeURIComponent(m.company_id)}"><b>${esc(plain(m.name))}</b></a>${synPill(m)}<div class="small muted">${p && D.cfg.secure ? (p.sent ? "masked update sent" : "joined, waiting for the group") : p ? `${fint(p.n_samples)} rows · update norm ${f3(p.update_norm)} · local AUC ${f3((p.metrics_after || {}).auc)} · ${esc(p.time)}` : m.last_login ? "has not submitted this round" : "has not signed in yet"}</div></div>${submitted.has(m.company_id) ? '<span class="pill info">submitted</span>' : m.disabled ? '<span class="pill bad">disabled</span>' : '<span class="pill">waiting</span>'}</div>`; }).join("") : '<div class="empty">no companies in this domain</div>'}`,
        "Training happens in each company's own portal; the host only sees the update when it arrives.")}
      ${card("Validation gate", D.validation_available ? `${chartBox("cGate", "short")}<div class="small muted mt">Best published ${f3(D.validation_best)} · acceptance floor ${D.validation_best != null ? f3(D.validation_best - D.cfg.gate_tolerance) : "–"} · gate ${D.cfg.gate ? "ON" : "OFF"} · <a href="#/domain/${d}/gate">details</a></div>` : '<div class="empty">no platform validation data for this domain</div>',
        "AUC of each published model on the platform's labelled validation set")}
     </div>
     <div class="grid g2">${card("Company-reported quality by round", H.length ? chartBox("c1") : '<div class="empty">no rounds yet: round 0 is the base model</div>', "AUC on companies' own held-out data, weighted by contribution: global model as received vs after local training")}
      ${card("Global model AUC per company", H.length ? chartBox("c2") : '<div class="empty">no rounds yet</div>', "How well each round's global model works on each company's data, before it trains")}</div>`;
    domainTopology(D);
    gateChart(D, H);
    chart("c1", {type: "line", data: {labels: H.map(r => "r" + (r.round - 1)), datasets: [lineDS("global model (before local training)", H.map(r => r.auc_before), 0), lineDS("after local training", H.map(r => r.auc_after), 1, {borderDash: [5, 4]})]}, options: {scales: {y: {suggestedMin: .5, suggestedMax: 1}}}});
    chart("c2", {type: "line", data: {labels: H.map(r => "r" + (r.round - 1)), datasets: per("metrics_before", "auc")}, options: {scales: {y: {suggestedMin: .5, suggestedMax: 1}}}});
  } else if (tab === "rounds") {
    if (!H.length) { body.innerHTML = card("Rounds", '<div class="empty">No aggregations yet. Round 0 is the base model; a round is merged once enough companies upload.</div>'); return; }
    body.innerHTML = `<div class="grid g2 mb">
      ${card("Update norm per company", chartBox("c3"), `L2 norm of the uploaded delta; dashed line: clipping limit ${D.cfg.max_update_norm}`)}
      ${card("Agreement with the aggregate", chartBox("c4"), "Cosine similarity between each update and the merged update (below 0 = pulling against the consensus)")}
      ${card("Contribution weight per round", chartBox("c5"), `FedAvg weight (row count, capped at ${fint(D.cfg.max_sample_weight)})`)}
      ${card("Local training loss", chartBox("c6"), "Final-epoch reconstruction loss reported with each update")}
      ${card("Global model movement", chartBox("c7"), "Size of each published step and distance of the global model from the base model")}
      ${card("Layer-wise step (latest round)", chartBox("c8"), "Which layers the latest merged update changed most")}</div>
     <div class="grid g2 mb">${card("Participation heatmap", `<div class="tablewrap">${participation(H, ids, names)}</div>`, "Cell = global-model AUC the company reported for that round (blank = did not take part)")}
      ${card("Pairwise update similarity (latest round)", `<div class="tablewrap">${pairwise(last, names)}</div>`, "Cosine similarity between companies' updates: which companies pull the model the same way")}</div>
     ${card("Round history", `<div class="tablewrap">${historyTable(H, d)}</div>`)}`;
    chart("c3", {type: "line", data: {labels: rounds, datasets: [...per("update_norm"), {label: "clip limit", noEndMarker: true, pointRadius: 0, data: H.map(() => D.cfg.max_update_norm), borderColor: Theme.C.red, borderDash: [6, 4], pointRadius: 0}]}, options: {scales: {y: {beginAtZero: true}}}});
    chart("c4", {type: "line", data: {labels: rounds, datasets: per("cos_to_aggregate")}, options: {scales: {y: {suggestedMin: -1, suggestedMax: 1}}}});
    chart("c5", {type: "bar", data: {labels: rounds, datasets: per("weight").map(x => ({...x, backgroundColor: x.borderColor}))}, options: {scales: {x: {stacked: true}, y: {stacked: true, max: 1}}}});
    chart("c6", {type: "line", data: {labels: rounds, datasets: per("train_loss")}});
    chart("c7", {type: "line", data: {labels: rounds, datasets: [lineDS("published step norm", H.map(r => r.global_step_norm), 0), lineDS("candidate step norm", H.map(r => r.candidate_step_norm ?? r.global_step_norm), 1, {borderDash: [4, 4]}), lineDS("distance from base model", H.map(r => r.distance_from_base), 2)]}, options: {scales: {y: {beginAtZero: true}}}});
    if (last) chart("c8", {type: "bar", data: {labels: Object.keys(last.layer_step_norms), datasets: [{label: "step norm", data: Object.values(last.layer_step_norms), backgroundColor: PALETTE[3]}]}, options: {indexAxis: "y", plugins: {legend: {display: false}}}});
  } else if (tab === "gate") {
    const v0 = D.validation0 || {};
    body.innerHTML = !D.validation_available ? card("Validation gate", '<div class="empty">No platform validation data for this domain: rounds are published without a check.</div>') : `
     <div class="note mb">Before publishing a round, the host scores the FedAvg result on its own labelled validation set (${fint(v0.rows)} rows, ${fint(v0.anomalies)} anomalous — platform data, no company data). It is published only if its AUC is at least the <b>best published AUC minus ${D.cfg.gate_tolerance}</b>; otherwise the previous model is kept, the round still advances, and the candidate is stored for audit. Gate is <b>${D.cfg.gate ? "ON" : "OFF"}</b>.</div>
     ${kpis([["base model (r0)", f3(v0.auc)], ["best published", f3(D.validation_best)], ["acceptance floor", D.validation_best != null ? f3(D.validation_best - D.cfg.gate_tolerance) : "–"], ["published now", f3(valNow)], ["rounds checked", H.filter(r => r.gate && (r.gate.candidate || {}).auc != null).length], ["rejected", rejected]])}
     ${card("Validation AUC by round", chartBox("cGate", "tall"), "Published model, every candidate (FedAvg result) and the acceptance floor; crosses mark rejected candidates", "mb")}
     ${card("Decisions", H.length ? `<div class="tablewrap"><table><tr><th>round</th><th>time</th><th class="num">candidate AUC</th><th class="num">best before</th><th class="num">floor</th><th>decision</th><th>reason</th></tr>
       ${H.slice().reverse().map(r => { const g = r.gate; return `<tr><td>${r.round}</td><td class="muted small">${esc(r.time)}</td><td class="num">${f3(g && (g.candidate || {}).auc)}</td><td class="num">${f3(g && g.best_before)}</td><td class="num">${g && g.best_before != null ? f3(g.best_before - g.tolerance) : "–"}</td><td>${gatePill(g)}</td><td class="small muted">${esc(g ? g.reason : "merged before the gate existed")}</td></tr>`; }).join("")}</table></div>` : '<div class="empty">no rounds yet</div>')}`;
    gateChart(D, H);
  } else if (tab === "companies") {
    body.innerHTML = card(`Companies in ${short(info.title)}`, `<div class="tablewrap">${companyTable(D.members, false)}</div>`, "Each company receives this domain's model, trains it on its own machine and uploads only the weight update.");
  } else if (tab === "model") {
    const c = D.base_card || {}, tr = c.training || {}, oc = c.overfitting_check || {}, ev = c.company_evaluation || {}, rl = c.recommended_local || {};
    const fc = (c.federated_simulation || {}).auc_by_round || [];
    body.innerHTML = !c.architecture ? card("Base model", `<div class="empty">${esc(D.init)}</div>`) : `
     ${kpis([["parameters", (c.architecture.match(/([\d,]+) parameters/) || [, "–"])[1]], ["input features", c.input_dim], ["selection AUC", f3(oc.selection_auc)], ["best epoch", `${tr.best_epoch} / ${tr.epochs_run}`], ["val / train error", f2(oc.val_over_train)], ["training rows", fint((c.trained_on || {}).train_rows)]])}
     <div class="grid g2 mb">${card("Model card", `<div class="kv"><div>architecture</div><div>${esc(c.architecture)}</div><div>anomaly score</div><div>${esc(c.score || "reconstruction error")}</div>
       <div>trained on</div><div>${fint((c.trained_on || {}).train_rows)} rows from ${(c.trained_on || {}).entities?.length} platform-owned ${esc(info.entity)}s</div><div>split</div><div>${esc((c.trained_on || {}).split)}</div>
       <div>hyperparameters</div><div class="mono">${esc(JSON.stringify(c.config || {}))}</div><div>chosen by</div><div>${esc(c.config_source || "")}</div>
       <div>local round</div><div>${rl.epochs ?? "–"} epoch(s), lr ${rl.lr ?? "–"}${rl.mu ? `, FedProx μ ${rl.mu}` : ""} <span class="muted small">(${esc(c.recommended_local_source || "default")})</span></div>
       <div>anomaly label</div><div>${esc(c.anomaly_definition)}</div></div>`)}
      ${card("Training curves", `${chartBox("c9")}`, "Train and validation loss per epoch, and the selection-set AUC the hyperparameters were chosen on")}</div>
     ${card("Offline check on company test sets", Object.keys(ev).length ? `<div class="tablewrap"><table><tr><th>company</th>${EVAL_COLS.map(k => `<th class="num">${k}</th>`).join("")}</tr>${Object.values(ev).map(e => `<tr><td>${esc(e.name)}</td>${EVAL_COLS.map(k => e[k] && e[k].auc ? `<td class="num">${f3(e[k].auc[0])}${e[k].auc[1] ? `<span class="muted small"> ±${f3(e[k].auc[1])}</span>` : ""}</td>` : '<td class="num muted">–</td>').join("")}</tr>`).join("")}</table></div>${fc.length ? chartBox("cFed", "short mt") : ""}` : '<div class="empty">no offline evaluation</div>',
       "Research run by scripts/train_base_models.py (not live data): test AUC per company for an untrained network, the base model as shipped, a model trained on the company alone, the base model after one local round, and simulated federation")}`;
    if (tr.train_loss_curve) chart("c9", {type: "line", data: {labels: tr.train_loss_curve.map((_, i) => i + 1), datasets: [lineDS("train loss", tr.train_loss_curve, 0, {pointRadius: 0, yAxisID: "y"}), lineDS("validation loss", tr.val_loss_curve, 1, {pointRadius: 0, yAxisID: "y"}), ...(tr.selection_auc_curve && tr.selection_auc_curve.length ? [lineDS("selection AUC", tr.selection_auc_curve, 2, {pointRadius: 0, borderDash: [4, 3], yAxisID: "y1"})] : [])]},
      options: {scales: {x: {title: {display: true, text: "epoch"}}, y: {position: "left", title: {display: true, text: "loss"}}, y1: {position: "right", grid: {drawOnChartArea: false}, title: {display: true, text: "AUC"}}}}});
    if (fc.length) { const cids = Object.keys(fc[0]); chart("cFed", {type: "line", data: {labels: fc.map((_, i) => "r" + i), datasets: cids.map((cid, i) => lineDS(ev[cid] ? ev[cid].name : cid, fc.map(r => r[cid]), i))}, options: {plugins: {title: {display: true, text: "simulated federation: test AUC per company by round"}}}}); }
  } else {
    body.innerHTML = card("Domain activity", `<div class="feed" style="max-height:none">${feed(D.events)}</div>`);
  }
}
function gateChart(D, H) {
  if (!D.validation_available) return;
  const pub = [(D.validation0 || {}).auc, ...H.map(r => r.published_validation_auc)];
  const cand = [null, ...H.map(r => ((r.gate || {}).candidate || {}).auc ?? null)];
  const rej = [null, ...H.map(r => r.gate && !r.gate.accepted ? ((r.gate.candidate || {}).auc ?? null) : null)];
  let best = -1; const floor = pub.map(v => { if (v != null) best = Math.max(best, v); return best < 0 ? null : best - D.cfg.gate_tolerance; });
  chart("cGate", {type: "line", data: {labels: pub.map((_, i) => "r" + i), datasets: [
    lineDS("published model", pub, 0), lineDS("candidate (FedAvg result)", cand, 1, {borderDash: [4, 4]}),
    {label: "rejected candidate", data: rej, borderColor: Theme.C.red, backgroundColor: Theme.C.red, showLine: false, pointRadius: 7, pointStyle: "crossRot", borderWidth: 2},
    lineDS("acceptance floor", floor, 3, {pointRadius: 0, borderDash: [2, 3], noEndMarker: true})]},
    options: {scales: {y: {title: {display: true, text: "validation AUC"}}}}});
}
function participation(H, ids, names) {
  return `<table class="heat"><tr><th>company</th>${H.map(r => `<th>r${r.round}</th>`).join("")}</tr>${ids.map(id => `<tr><td style="text-align:left">${esc(names[id])}</td>${H.map(r => { const c = r.clients.find(x => x.company_id === id); const v = c ? (c.metrics_before || {}).auc : null; return `<td style="background:${c ? heat(v ?? .5, .5, 1) : "#f6f7f9"}" title="${c ? "rows " + c.n_samples + ", norm " + f3(c.update_norm) : "did not participate"}">${c ? (v != null ? v.toFixed(2) : "✓") : ""}</td>`; }).join("")}</tr>`).join("")}</table>`;
}
function pairwise(last, names) {
  if (last && last.secure) return '<div class="empty">hidden by secure aggregation: the host saw only the sum</div>';
  if (!last || last.pair_ids.length < 2) return '<div class="empty">needs a round with at least 2 companies</div>';
  const ids = last.pair_ids;
  return `<table class="heat"><tr><th></th>${ids.map(i => `<th>${esc(names[i] || i)}</th>`).join("")}</tr>${ids.map((a, i) => `<tr><td style="text-align:left">${esc(names[a] || a)}</td>${ids.map((b, j) => `<td style="background:${heat(last.pairwise_cos[i][j], -1, 1)}">${last.pairwise_cos[i][j].toFixed(2)}</td>`).join("")}</tr>`).join("")}</table>`;
}
function historyTable(H, d) {
  return `<table><tr><th>round</th><th>time</th><th>companies (rows · norm · cos · AUC before→after)</th><th class="num">step norm</th><th class="num">AUC before</th><th class="num">AUC after</th><th>validation gate</th><th>model</th></tr>
  ${H.slice().reverse().map(r => `<tr><td><b>${r.round}</b>${r.forced ? ' <span class="pill warn">forced</span>' : ""}</td><td class="muted small">${esc(r.time)}</td>
   <td>${r.clients.map(c => `<div><b>${esc(c.company)}</b> <span class="muted small">${r.secure ? "masked" : `${fint(c.n_samples)} · ${f3(c.update_norm)} · ${f2(c.cos_to_aggregate)} · ${f3((c.metrics_before || {}).auc)}→${f3((c.metrics_after || {}).auc)}`}</span> ${flagPills(c.flags)}</div>`).join("")}</td>
   <td class="num">${f3(r.global_step_norm)}</td><td class="num">${f3(r.auc_before)}</td><td class="num">${f3(r.auc_after)}</td><td>${gatePill(r.gate)}</td>
   <td><a href="#" onclick="dl('${d}',${r.round});return false">.npz</a></td></tr>`).join("")}</table>`;
}
async function dl(d, r) {
  const res = await fetch(`/api/admin/domains/${d}/model/${r}`, {headers: {Authorization: "Bearer " + TOKEN}});
  if (!res.ok) return alert("download failed");
  const a = document.createElement("a"); a.href = URL.createObjectURL(await res.blob()); a.download = `${d}_round${r}.npz`; a.click();
}

// ---------- company ----------
function renderCompany(cid, C) {
  const U = C.updates_detail;
  $("main").innerHTML = `<div class="crumbs"><a href="#/">Overview</a> / <a href="#/domain/${C.domain}">${short(C.domain_title)}</a> / Companies</div>
   <div class="top"><div><h1>${esc(plain(C.name))} ${synPill(C)} ${statusPill(C)}</h1><div class="sub"><span class="mono">${esc(C.company_id)}</span> · domain <a href="#/domain/${C.domain}">${esc(C.domain_title)}</a> · registered ${esc(C.registered)}</div></div>
   <div class="row" style="flex-wrap:nowrap"><button class="ghost" id="rpw">Reset password</button><button class="danger" id="tog">${C.disabled ? "Enable" : "Disable"} account</button></div></div>
   <div id="cMsg"></div>
   <div class="note mb">Training happens <b>on the company's own machine</b>, in its company portal: sign in → download model → prepare data → train → upload. The host only receives the weight update and summary metrics.</div>
   ${kpis([["updates", C.updates], ["rows contributed", fint(C.rows_contributed)], ["domain rounds", C.domain_rounds], ["participation", C.domain_rounds ? Math.round(100 * C.updates / C.domain_rounds) + "%" : "–"], ["last local AUC", f3(C.last_auc_after)], ["flagged updates", C.flags]])}
   <div class="grid g2 mb">${card("AUC on own held-out data", U.length ? chartBox("k1") : '<div class="empty">no merged updates yet</div>', "Reported by the company: the global model as received vs after its local training")}
    ${card("Update norm and agreement", U.length ? chartBox("k2") : '<div class="empty">no merged updates yet</div>', "Size of each update and its cosine similarity with the merged update")}</div>
   ${card("Updates", `<div class="tablewrap">${U.length ? `<table><tr><th>round</th><th>submitted</th><th class="num">rows</th><th class="num">weight</th><th class="num">norm</th><th class="num">cos</th><th class="num">loss</th><th class="num">epochs / lr / μ</th><th class="num">train s</th><th class="num">AUC before→after</th><th>flags</th></tr>${U.slice().reverse().map(u => `<tr><td>${u.round}</td><td class="muted small">${esc(u.submitted)}</td><td class="num">${fint(u.n_samples)}</td><td class="num">${f2(u.weight)}</td><td class="num">${f3(u.update_norm)}</td><td class="num">${f2(u.cos_to_aggregate)}</td><td class="num">${f3(u.train_loss)}</td><td class="num">${u.epochs ?? "–"} / ${u.lr ?? "–"} / ${u.mu ?? 0}</td><td class="num">${f2(u.train_seconds)}</td><td class="num">${f3((u.metrics_before || {}).auc)}→${f3((u.metrics_after || {}).auc)}</td><td>${flagPills(u.flags)}${u.dp ? ` <span class="pill info">${u.dp.epsilon ? `private, ε ${f2(u.dp.spent)} of ${u.dp.epsilon}` : "noise"}</span>` : ""}</td></tr>`).join("")}</table>` : '<div class="empty">no merged updates yet</div>'}</div>`, "", "mb")}
   ${card("Activity", `<div class="feed">${feed(C.events)}</div>`)}`;
  const L = U.map(u => "r" + u.round);
  chart("k1", {type: "line", data: {labels: L, datasets: [lineDS("global model (received)", U.map(u => (u.metrics_before || {}).auc), 0), lineDS("after local training", U.map(u => (u.metrics_after || {}).auc), 1)]}, options: {scales: {y: {suggestedMin: .5, suggestedMax: 1}}}});
  chart("k2", {type: "line", data: {labels: L, datasets: [lineDS("update norm", U.map(u => u.update_norm), 0, {yAxisID: "y"}), lineDS("cos to aggregate", U.map(u => u.cos_to_aggregate), 2, {yAxisID: "y1"})]}, options: {scales: {y: {beginAtZero: true, position: "left"}, y1: {min: -1, max: 1, position: "right", grid: {drawOnChartArea: false}}}}});
  $("rpw").onclick = async () => { if (!confirm("Issue a new password? The old one stops working.")) return; let r;
    try { r = await api(`/api/admin/companies/${cid}/reset-password`, {method: "POST"}); } catch (e) { $("cMsg").innerHTML = `<div class="msg err">${esc(e.message)}</div>`; return; } lastSig = "hold"; $("cMsg").innerHTML = `<div class="cred mb">New password for <b>${esc(cid)}</b>: <span class="mono">${esc(r.password)}</span><br><span class="muted small">Shown once. Give it to the company.</span></div>`; };
  $("tog").onclick = async () => { try { await api(`/api/admin/companies/${cid}/toggle`, {method: "POST"}); render(true); } catch (e) { $("cMsg").innerHTML = `<div class="msg err">${esc(e.message)}</div>`; } };
}

// ---------- companies ----------
function renderCompanies() {
  $("main").innerHTML = `<div class="top"><div><h1>Companies</h1><div class="sub">Register a company into a domain. It signs in with these credentials, gets its own dashboard and receives that domain's model.</div></div></div>
  ${card("Register a company", `<div class="row"><div class="field"><label>Company name</label><input id="regName" placeholder="e.g. Nordic Labs" style="width:220px"></div>
   <div class="field"><label>Domain</label><select id="regDom">${Object.entries(OV.domains).map(([d, x]) => `<option value="${d}">${esc(x.title)}</option>`).join("")}</select></div>
   <div class="field"><label>Company id (optional)</label><input id="regId" placeholder="auto from name"></div><button id="regBtn">Register</button></div><div id="regMsg"></div>`, "", "mb")}
  ${card(`All companies (${OV.companies.length})`, `<div class="tablewrap" id="compTable">${companyTable(OV.companies, true)}</div>`)}`;
  $("regBtn").onclick = async () => {
    try {
      const r = await api("/api/admin/companies", {method: "POST", body: JSON.stringify({name: $("regName").value, domain: $("regDom").value, company_id: $("regId").value || null})});
      lastSig = "hold";
      $("regMsg").innerHTML = `<div class="cred">Registered <b>${esc(r.company_id)}</b> in <b>${esc(r.domain)}</b>. Password: <span class="mono">${esc(r.password)}</span><br><span class="muted small">Shown once. Give both to the company; only a salted hash is stored.</span></div>`;
      $("regName").value = $("regId").value = "";
      OV = await api("/api/admin/overview"); sidebar(); $("compTable").innerHTML = companyTable(OV.companies, true);
    } catch (e) { $("regMsg").innerHTML = `<div class="msg err">${esc(e.message)}</div>`; }
  };
}

// ---------- first-visit guide ----------
const GUIDE = [
  {title: "Welcome to the host console", text: "You run the federation from here. Companies train on their own machines; you see their weight updates and scores, never their data."},
  {sel: "#netCard", title: "The whole federation at a glance", text: "Companies on the left send updates to the host, which publishes one shared model per domain on the right. Dots move along the lines as things happen."},
  {sel: ".domgrid", title: "One card per domain", text: "See the current round, how many updates are in and how good the published model is. Open a card for the details."},
  {sel: '.side a[href="#/companies"]', title: "Add companies here", text: "Register a company and hand over the id and password it shows you. That account opens the company's own dashboard, never this one."},
  {sel: '.side a[href="#/activity"]', title: "Everything is logged", text: "Sign-ins, updates, merges and rejected models are all listed here. You can replay this guide from the menu."},
];
async function guide(force) {
  if (force) { if ((location.hash || "#/") !== "#/") location.hash = "#/"; await render(true); Tour.start(GUIDE, "tour:admin"); }
  else if (route().page === "overview") Tour.first(GUIDE, "tour:admin");
}

// ---------- start ----------
function start() {
  $("login").style.display = "none"; $("app").style.display = "";
  lastSig = null; render(true).then(() => { if (TOKEN) setTimeout(guide, 900); }); clearInterval(timer);
  timer = setInterval(() => { if (!document.hidden && lastSig !== "hold") render(); }, 3000);
}
window.addEventListener("hashchange", () => { lastSig = null; window.scrollTo(0, 0); render(true); });
if (TOKEN) start(); else { $("login").style.display = ""; loginPage(); }
