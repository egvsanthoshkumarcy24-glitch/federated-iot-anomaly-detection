// Host console: overview, per-domain analytics, per-company analytics, company management, activity.
const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const f3 = v => v == null || Number.isNaN(v) ? "–" : Number(v).toFixed(3);
const f2 = v => v == null || Number.isNaN(v) ? "–" : Number(v).toFixed(2);
const fint = v => v == null ? "–" : Number(v).toLocaleString();
const PALETTE = ["#2f6fde", "#e0742b", "#1f9d6b", "#a24bd0", "#d4436b", "#3fa7c4", "#8a8f2a", "#6d5bd0"];
let TOKEN = sessionStorage.getItem("hostToken");
let charts = [], timer = null, lastHash = null;

const EVAL_COLS = ["random init", "base zero-shot", "local only", "base + 1 round", "federated"];
function fedNote(card) {
  const fc = (card.federated_simulation || {}).auc_by_round || [];
  if (!fc.length) return "";
  const m = fc.map(r => Object.values(r).reduce((a, b) => a + b, 0) / Object.values(r).length);
  return `<div class="sub mt" style="font-size:12px">Simulated FedAvg, mean company AUC by round: ${m.map((v, i) => "r" + i + " " + f3(v)).join(" · ")}</div>`;
}
async function api(path, opts = {}) {
  const r = await fetch(path, {...opts, headers: {"content-type": "application/json", "Authorization": "Bearer " + TOKEN, ...(opts.headers || {})}});
  if (r.status === 401) { logout(); throw new Error("host login required"); }
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.detail || r.statusText);
  return j;
}
function logout() { sessionStorage.removeItem("hostToken"); TOKEN = null; $("app").style.display = "none"; $("login").style.display = ""; }
$("loginBtn").onclick = async () => {
  try {
    const r = await fetch("/api/admin/login", {method: "POST", headers: {"content-type": "application/json"}, body: JSON.stringify({password: $("pw").value})});
    const j = await r.json(); if (!r.ok) throw new Error(j.detail);
    TOKEN = j.token; sessionStorage.setItem("hostToken", TOKEN); start();
  } catch (e) { $("loginMsg").innerHTML = `<div class="msg err">${esc(e.message)}</div>`; }
};
$("pw").addEventListener("keydown", e => { if (e.key === "Enter") $("loginBtn").click(); });

function destroyCharts() { charts.forEach(c => c.destroy()); charts = []; }
function chart(id, cfg) {
  const el = $(id); if (!el) return;
  cfg.options = Object.assign({responsive: true, maintainAspectRatio: false, animation: false,
    plugins: {legend: {labels: {boxWidth: 12, font: {size: 11}}}}, interaction: {mode: "nearest", intersect: false}}, cfg.options || {});
  charts.push(new Chart(el, cfg));
}
const lineDS = (label, data, i, extra = {}) => ({label, data, borderColor: PALETTE[i % 8], backgroundColor: PALETTE[i % 8] + "33", tension: .25, pointRadius: 3, spanGaps: true, ...extra});
const heat = (v, lo = 0, hi = 1) => { if (v == null) return "#f3f4f6"; const t = Math.max(0, Math.min(1, (v - lo) / (hi - lo))); return `hsl(${Math.round(t * 130)},60%,${88 - t * 30}%)`; };
const flagPills = fl => (fl || []).map(f => `<span class="pill ${f === "clipped" ? "warn" : "bad"}">${esc(f)}</span>`).join(" ");

let OV = null;
async function sidebar() {
  OV = await api("/api/admin/overview");
  const h = location.hash || "#/";
  const a = (href, txt) => `<a href="${href}" class="${h === href ? "active" : ""}">${txt}</a>`;
  $("side").innerHTML = `<div class="brand">Federated Host<small>anomaly detection platform</small></div>
    ${a("#/", "Overview")}${a("#/companies", "Companies")}${a("#/activity", "Activity log")}
    <div class="sec">Domains</div>${Object.entries(OV.domains).map(([d, x]) => a("#/domain/" + d, `${esc(x.title.split("/")[0])} <span class="pill" style="float:right">r${x.round}</span>`)).join("")}
    <div class="sec">Session</div><a href="#" onclick="logout();return false">Sign out</a>`;
}

async function render() {
  const h = location.hash || "#/";
  const fresh = h !== lastHash; lastHash = h;
  try {
    await sidebar();
    if (h.startsWith("#/domain/")) await renderDomain(decodeURIComponent(h.slice(9)), fresh);
    else if (h.startsWith("#/company/")) await renderCompany(decodeURIComponent(h.slice(10)));
    else if (h === "#/companies") await renderCompanies(fresh);
    else if (h === "#/activity") renderActivity();
    else renderOverview();
  } catch (e) { $("main").innerHTML = `<div class="msg err">${esc(e.message)}</div>`; }
}

function kpis(items) { return `<div class="grid g6 mb">${items.map(([l, v]) => `<div class="card kpi"><div class="v">${v}</div><div class="l">${l}</div></div>`).join("")}</div>`; }

function renderOverview() {
  destroyCharts();
  const t = OV.totals, D = OV.domains;
  $("main").innerHTML = `<div class="top"><div><h1>Federation overview</h1><div class="sub">${esc(OV.note)}</div></div><div class="sub" id="clock"></div></div>
  ${kpis([["companies", t.companies], ["domains", t.domains], ["global rounds", t.rounds], ["updates received", fint(t.updates)], ["rows trained at companies", fint(t.rows)], ["pending updates", t.pending]])}
  <div class="grid g4 mb">${Object.entries(D).map(([d, x]) => `<div class="card domcard" onclick="location.hash='#/domain/${d}'">
     <div class="t">${esc(x.title)}</div><div class="sub" style="font-size:12px;min-height:34px">${esc(x.dataset)}</div>
     <div class="kv mt"><div>round</div><div><b>${x.round}</b> ${x.init.startsWith("pre") ? '<span class="pill ok">base model</span>' : '<span class="pill warn">random init</span>'}</div>
     <div>members</div><div>${x.members}</div><div>this round</div><div>${x.pending} / ${x.cfg.min_clients} updates</div>
     <div>global AUC</div><div>${f3(x.auc_before)} ${x.auc_after != null ? `<span class="muted">(local ${f3(x.auc_after)})</span>` : ""}</div>
     <div>last aggregation</div><div>${esc(x.last_aggregation || "never")}</div><div>flagged updates</div><div>${x.flagged ? `<span class="pill bad">${x.flagged}</span>` : "0"}</div></div>
     <div class="bar mt"><div style="width:${Math.min(100, 100 * x.pending / x.cfg.min_clients)}%"></div></div></div>`).join("")}</div>
  <div class="grid g2 mb"><div class="card"><h2>Global model AUC by round</h2><div class="sub" style="font-size:12px">Weighted mean AUC of the global model on each participating company's own held-out data (reported by the companies)</div><div class="chart"><canvas id="cAuc"></canvas></div></div>
    <div class="card"><h2>Participation</h2><div class="chart"><canvas id="cPart"></canvas></div></div></div>
  <div class="grid g2"><div class="card"><h2>Companies</h2><div class="tablewrap">${companyTable(OV.companies, true)}</div></div>
    <div class="card"><h2>Recent activity</h2><div class="feed">${feed(OV.events)}</div></div></div>`;
  const maxR = Math.max(1, ...Object.values(D).map(x => x.auc_trend.length));
  chart("cAuc", {type: "line", data: {labels: Array.from({length: maxR}, (_, i) => "r" + i), datasets: Object.entries(D).map(([d, x], i) => lineDS(x.title.split("/")[0], x.auc_trend, i))},
    options: {scales: {y: {suggestedMin: .5, suggestedMax: 1, title: {display: true, text: "AUC"}}, x: {title: {display: true, text: "global model round that was evaluated"}}}}});
  chart("cPart", {type: "bar", data: {labels: Object.values(D).map(x => x.title.split("/")[0]), datasets: [
    {label: "members", data: Object.values(D).map(x => x.members), backgroundColor: PALETTE[0]},
    {label: "updates received", data: Object.values(D).map(x => x.updates), backgroundColor: PALETTE[1]},
    {label: "model downloads", data: Object.values(D).map(x => x.downloads), backgroundColor: PALETTE[2]}]}});
}

function companyTable(rows, withDomain) {
  if (!rows.length) return `<p class="muted">No companies registered yet. Go to <a href="#/companies">Companies</a>.</p>`;
  return `<table><tr><th>company</th>${withDomain ? "<th>domain</th>" : ""}<th>status</th><th class="num">updates</th><th class="num">rows</th><th class="num">last local AUC</th><th>last seen</th><th>training</th></tr>
  ${rows.map(c => `<tr><td><a href="#/company/${encodeURIComponent(c.company_id)}">${esc(c.name)}</a><div class="muted mono">${esc(c.company_id)}</div></td>
   ${withDomain ? `<td><a href="#/domain/${c.domain}">${esc(c.domain)}</a></td>` : ""}
   <td>${c.disabled ? '<span class="pill bad">disabled</span>' : c.pending ? '<span class="pill info">submitted</span>' : c.last_login ? '<span class="pill ok">active</span>' : '<span class="pill">never logged in</span>'} ${c.flags ? `<span class="pill bad">${c.flags} flagged</span>` : ""}</td>
   <td class="num">${c.updates}</td><td class="num">${fint(c.rows_contributed)}</td><td class="num">${f3(c.last_auc_after)}</td><td class="muted">${esc(c.last_seen || "–")}</td><td>${c.portal_url ? `<a href="${esc(c.portal_url)}" target="_blank" rel="noopener">open portal ↗</a>` : '<span class="muted">on company machine</span>'}</td></tr>`).join("")}</table>`;
}
function feed(ev) {
  const icon = {login: "🔑", download: "⬇", update: "⬆", aggregate: "Σ", register: "＋", domain: "◆", config: "⚙", account: "⚑"};
  return ev.length ? ev.map(e => `<div><span class="t">${esc(e.time)}</span>${icon[e.kind] || "•"} ${esc(e.msg)}</div>`).join("") : '<p class="muted">no activity yet</p>';
}
function renderActivity() {
  destroyCharts();
  $("main").innerHTML = `<div class="top"><div><h1>Activity log</h1><div class="sub">Logins, model downloads, updates, aggregations (latest 60)</div></div></div><div class="card feed" style="max-height:none">${feed(OV.events)}</div>`;
}

async function renderDomain(d, fresh) {
  const D = await api("/api/admin/domains/" + encodeURIComponent(d));
  if (!fresh && document.activeElement && document.activeElement.tagName === "INPUT") return;  // don't wipe a field being edited
  destroyCharts();
  const H = D.history, info = D.info, last = H[H.length - 1];
  const names = {}; D.members.forEach(m => names[m.company_id] = m.name); H.forEach(r => r.clients.forEach(c => names[c.company_id] = c.company));
  const ids = Object.keys(names);
  const rounds = H.map(r => "r" + r.round);
  const per = (key, sub) => ids.map((id, i) => lineDS(names[id], H.map(r => { const c = r.clients.find(x => x.company_id === id); if (!c) return null; const v = sub ? (c[key] || {})[sub] : c[key]; return v ?? null; }), i));
  const card = D.base_card || {}, tr = card.training || {}, oc = card.overfitting_check || {}, ev = card.company_evaluation || {};
  $("main").innerHTML = `<div class="top"><div><h1>${esc(info.title)}</h1><div class="sub">${esc(info.summary)}</div>
     <div class="sub mt" style="font-size:12px">Dataset: <a href="${esc(info.dataset_url)}" target="_blank" rel="noopener">${esc(info.dataset)}</a> · entity: ${esc(info.entity)} · window: ${esc(info.window)}</div></div>
     <div class="right"><button id="aggBtn" ${D.pending.length ? "" : "disabled"}>Aggregate now (${D.pending.length} pending)</button>
     <div class="row mt" style="justify-content:flex-end"><div class="field"><label>min companies per round</label><input id="minc" type="number" min="1" value="${D.cfg.min_clients}" style="width:90px"></div><div class="field"><label>validation gate</label><label style="font-weight:normal"><input id="gateOn" type="checkbox" ${D.cfg.gate ? "checked" : ""} ${D.validation_available ? "" : "disabled"}> on</label></div><div class="field"><label>max AUC drop</label><input id="gateTol" type="number" step="0.001" min="0" max="0.5" value="${D.cfg.gate_tolerance}" style="width:80px"></div><button class="ghost" id="cfgBtn">Save</button></div><div id="domMsg"></div></div></div>
  ${kpis([["global round", D.round], ["members", D.members.length], ["this round", `${D.pending.length} / ${D.cfg.min_clients}`], ["rows trained (all rounds)", fint(H.reduce((a, r) => a + r.total_samples, 0))], ["distance from base", last ? f3(last.distance_from_base) : "0"], ["validation AUC (published)", f3(last ? last.published_validation_auc : (D.validation0 || {}).auc)], ["rejected rounds", H.filter(r => r.gate && !r.gate.accepted).length], ["flagged updates", H.reduce((a, r) => a + r.flagged, 0)]])}
  ${gateCard(D, H)}
  <div class="card mb"><h2>Current round ${D.round}: submitted updates</h2>${D.pending.length ? `<table><tr><th>company</th><th class="num">rows</th><th class="num">update norm</th><th class="num">local AUC after training</th><th>submitted</th></tr>${D.pending.map(p => `<tr><td>${esc(p.company)}</td><td class="num">${fint(p.n_samples)}</td><td class="num">${f3(p.update_norm)} ${p.clipped ? '<span class="pill warn">clipped</span>' : ""}</td><td class="num">${f3((p.metrics_after || {}).auc)}</td><td class="muted">${esc(p.time)}</td></tr>`).join("")}</table>` : `<p class="muted">Waiting for companies. The round is aggregated automatically once ${D.cfg.min_clients} companies have uploaded.</p>`}</div>
  <div class="grid g2 mb">
    <div class="card"><h2>Model quality by round</h2><div class="sub" style="font-size:12px">AUC on companies' own held-out data, weighted by contribution: the global model as received vs after local training</div><div class="chart"><canvas id="c1"></canvas></div></div>
    <div class="card"><h2>Global model AUC per company</h2><div class="sub" style="font-size:12px">How well each round's global model works on each company's data before it trains</div><div class="chart"><canvas id="c2"></canvas></div></div>
    <div class="card"><h2>Update norm per company</h2><div class="sub" style="font-size:12px">L2 norm of the uploaded delta. Dashed: clipping limit ${D.cfg.max_update_norm}</div><div class="chart"><canvas id="c3"></canvas></div></div>
    <div class="card"><h2>Agreement with the aggregate</h2><div class="sub" style="font-size:12px">Cosine similarity between each update and the round's aggregated update (below 0 = opposing the consensus)</div><div class="chart"><canvas id="c4"></canvas></div></div>
    <div class="card"><h2>Contribution weight per round</h2><div class="sub" style="font-size:12px">FedAvg weight (row count, capped at ${fint(D.cfg.max_sample_weight)})</div><div class="chart"><canvas id="c5"></canvas></div></div>
    <div class="card"><h2>Local training loss</h2><div class="sub" style="font-size:12px">Final-epoch reconstruction loss reported with each update</div><div class="chart"><canvas id="c6"></canvas></div></div>
    <div class="card"><h2>Global model movement</h2><div class="sub" style="font-size:12px">Size of each aggregated step and distance of the global model from the base model</div><div class="chart"><canvas id="c7"></canvas></div></div>
    <div class="card"><h2>Layer-wise step (latest round)</h2><div class="chart"><canvas id="c8"></canvas></div></div>
  </div>
  <div class="grid g2 mb">
    <div class="card"><h2>Participation heatmap</h2><div class="sub" style="font-size:12px">Cell = global-model AUC the company reported for that round (blank = did not take part)</div><div class="tablewrap mt">${participation(H, ids, names)}</div></div>
    <div class="card"><h2>Pairwise update similarity (latest round)</h2><div class="sub" style="font-size:12px">Cosine similarity between companies' updates: shows which companies pull the model the same way</div><div class="tablewrap mt">${pairwise(last, names)}</div></div>
  </div>
  <div class="card mb"><h2>Members</h2><div class="tablewrap">${companyTable(D.members, false)}</div></div>
  <div class="card mb"><h2>Round history</h2><div class="tablewrap">${historyTable(H, d)}</div></div>
  <div class="grid g2 mb">
    <div class="card"><h2>Base model (round 0)</h2>${card.architecture ? `<div class="kv"><div>architecture</div><div>${esc(card.architecture)}</div><div>trained on</div><div>${fint((card.trained_on || {}).train_rows)} rows from ${(card.trained_on || {}).entities?.length} platform-owned ${esc(info.entity)}s</div><div>split</div><div>${esc((card.trained_on || {}).split)}</div><div>hyperparameters</div><div>${esc(JSON.stringify(card.config || {}))} <span class="muted">(${esc(card.config_source || "")})</span></div><div>anomaly score</div><div>${esc(card.score || "reconstruction error")}</div><div>selection AUC</div><div>${f3(oc.selection_auc)} <span class="muted">(platform-owned labelled set)</span></div><div>early stopping</div><div>best epoch ${tr.best_epoch} of ${tr.epochs_run}</div><div>train / val error</div><div>${f3(oc.train_error)} / ${f3(oc.val_error)} (ratio ${f2(oc.val_over_train)})</div><div>anomaly label</div><div>${esc(card.anomaly_definition)}</div></div><div class="chart short mt"><canvas id="c9"></canvas></div>` : `<p class="muted">${esc(D.init)}</p>`}</div>
    <div class="card"><h2>Offline check of the base model</h2><div class="sub" style="font-size:12px">From scripts/train_base_models.py (research run, not live data): AUC on each company's held-out test set</div>${Object.keys(ev).length ? `<table class="mt"><tr><th>company</th><th class="num">random init</th><th class="num">base zero-shot</th><th class="num">local only</th><th class="num">base + 1 round</th><th class="num">federated</th></tr>${Object.values(ev).map(e => `<tr><td>${esc(e.name)}</td>${EVAL_COLS.map(k => e[k] && e[k].auc ? `<td class="num">${f3(e[k].auc[0])}${e[k].auc[1] ? `<span class="muted"> ±${f3(e[k].auc[1])}</span>` : ""}</td>` : '<td class="num muted">–</td>').join("")}</tr>`).join("")}</table>${fedNote(card)}` : '<p class="muted">no offline evaluation</p>'}</div>
  </div>
  <div class="card"><h2>Domain activity</h2><div class="feed">${feed(D.events)}</div></div>`;
  $("aggBtn").onclick = async () => { try { const r = await api(`/api/admin/domains/${d}/aggregate`, {method: "POST"}); $("domMsg").innerHTML = `<div class="msg ok">Aggregated round ${r.round}</div>`; render(); } catch (e) { $("domMsg").innerHTML = `<div class="msg err">${esc(e.message)}</div>`; } };
  $("cfgBtn").onclick = async () => { try { await api(`/api/admin/domains/${d}/config`, {method: "POST", body: JSON.stringify({min_clients: +$("minc").value, gate: $("gateOn").checked, gate_tolerance: +$("gateTol").value})}); $("domMsg").innerHTML = `<div class="msg ok">Saved</div>`; } catch (e) { $("domMsg").innerHTML = `<div class="msg err">${esc(e.message)}</div>`; } };
  if (D.validation_available) {
    const pub = [(D.validation0 || {}).auc, ...H.map(r => r.published_validation_auc)];
    const cand = [null, ...H.map(r => ((r.gate || {}).candidate || {}).auc ?? null)];
    const rej = [null, ...H.map(r => r.gate && !r.gate.accepted ? ((r.gate.candidate || {}).auc ?? null) : null)];
    let best = -1; const floor = pub.map(v => { if (v != null) best = Math.max(best, v); return best < 0 ? null : best - D.cfg.gate_tolerance; });
    chart("cGate", {type: "line", data: {labels: pub.map((_, i) => "r" + i), datasets: [
      lineDS("published model", pub, 0), lineDS("candidate (FedAvg result)", cand, 1, {borderDash: [4, 4]}),
      {label: "rejected candidate", data: rej, borderColor: "#d64545", backgroundColor: "#d64545", showLine: false, pointRadius: 6, pointStyle: "crossRot"},
      lineDS("acceptance floor (best − tolerance)", floor, 3, {pointRadius: 0, borderDash: [2, 3]})]},
      options: {scales: {y: {title: {display: true, text: "AUC on platform validation set"}}}}});
  }
  chart("c1", {type: "line", data: {labels: rounds.map((r, i) => "r" + i + "→" + r), datasets: [lineDS("global model (before local training)", H.map(r => r.auc_before), 0), lineDS("after local training", H.map(r => r.auc_after), 1, {borderDash: [5, 4]})]}, options: {scales: {y: {suggestedMin: .5, suggestedMax: 1}}}});
  chart("c2", {type: "line", data: {labels: H.map(r => "r" + (r.round - 1)), datasets: per("metrics_before", "auc")}, options: {scales: {y: {suggestedMin: .5, suggestedMax: 1}}}});
  chart("c3", {type: "line", data: {labels: rounds, datasets: [...per("update_norm"), {label: "clip limit", data: H.map(() => D.cfg.max_update_norm), borderColor: "#c23b3b", borderDash: [6, 4], pointRadius: 0}]}, options: {scales: {y: {beginAtZero: true}}}});
  chart("c4", {type: "line", data: {labels: rounds, datasets: per("cos_to_aggregate")}, options: {scales: {y: {suggestedMin: -1, suggestedMax: 1}}}});
  chart("c5", {type: "bar", data: {labels: rounds, datasets: per("weight").map(x => ({...x, backgroundColor: x.borderColor}))}, options: {scales: {x: {stacked: true}, y: {stacked: true, max: 1}}}});
  chart("c6", {type: "line", data: {labels: rounds, datasets: per("train_loss")}});
  chart("c7", {type: "line", data: {labels: rounds, datasets: [lineDS("aggregated step norm", H.map(r => r.global_step_norm), 0), lineDS("distance from base model", H.map(r => r.distance_from_base), 2)]}, options: {scales: {y: {beginAtZero: true}}}});
  if (last) chart("c8", {type: "bar", data: {labels: Object.keys(last.layer_step_norms), datasets: [{label: "step norm", data: Object.values(last.layer_step_norms), backgroundColor: PALETTE[3]}]}, options: {indexAxis: "y", plugins: {legend: {display: false}}}});
  if (tr.train_loss_curve) chart("c9", {type: "line", data: {labels: tr.train_loss_curve.map((_, i) => i + 1), datasets: [lineDS("train loss", tr.train_loss_curve, 0, {pointRadius: 0}), lineDS("validation loss", tr.val_loss_curve, 1, {pointRadius: 0})]}, options: {scales: {x: {title: {display: true, text: "epoch"}}}}});
}
function participation(H, ids, names) {
  if (!H.length) return '<p class="muted">no rounds yet</p>';
  return `<table class="heat"><tr><th>company</th>${H.map(r => `<th>r${r.round}</th>`).join("")}</tr>${ids.map(id => `<tr><td style="text-align:left">${esc(names[id])}</td>${H.map(r => { const c = r.clients.find(x => x.company_id === id); const v = c ? (c.metrics_before || {}).auc : null; return `<td style="background:${c ? heat(v ?? .5, .5, 1) : "#f6f7f9"}" title="${c ? "rows " + c.n_samples + ", norm " + f3(c.update_norm) : "did not participate"}">${c ? (v != null ? v.toFixed(2) : "✓") : ""}</td>`; }).join("")}</tr>`).join("")}</table>`;
}
function pairwise(last, names) {
  if (!last || last.pair_ids.length < 2) return '<p class="muted">needs a round with at least 2 companies</p>';
  const ids = last.pair_ids;
  return `<table class="heat"><tr><th></th>${ids.map(i => `<th>${esc(names[i] || i)}</th>`).join("")}</tr>${ids.map((a, i) => `<tr><td style="text-align:left">${esc(names[a] || a)}</td>${ids.map((b, j) => `<td style="background:${heat(last.pairwise_cos[i][j], -1, 1)}">${last.pairwise_cos[i][j].toFixed(2)}</td>`).join("")}</tr>`).join("")}</table>`;
}
function gatePill(g) {
  if (!g) return '<span class="muted">–</span>';
  const c = g.candidate || {};
  const auc = c.auc != null ? ` ${f3(c.auc)}` : "";
  if (!g.accepted) return `<span class="pill bad" title="${esc(g.reason)}">rejected${auc}</span>`;
  if (c.auc == null) return `<span class="pill" title="${esc(g.reason)}">unchecked</span>`;
  return `<span class="pill ${g.enabled ? "ok" : ""}" title="${esc(g.reason)}">${g.enabled ? "passed" : "gate off"}${auc}</span>`;
}
function gateCard(D, H) {
  if (!D.validation_available) return `<div class="card mb"><h2>Validation gate</h2><p class="muted">No platform validation data for this domain: rounds are published without a check.</p></div>`;
  const v0 = D.validation0 || {}, lastG = H.length ? H[H.length - 1].gate : null;
  return `<div class="card mb"><h2>Validation gate</h2>
   <div class="sub" style="font-size:12px">Before publishing a round, the host scores the FedAvg result on its own labelled validation set (${fint(v0.rows)} rows, ${fint(v0.anomalies)} anomalous; platform data, no company data). It is published only if its AUC is at least the best published AUC minus ${D.cfg.gate_tolerance}; otherwise the previous model is kept and the candidate is stored for audit. Gate is <b>${D.cfg.gate ? "ON" : "OFF"}</b>.</div>
   <div class="grid g2 mt"><div class="chart"><canvas id="cGate"></canvas></div>
   <div class="kv"><div>base model (r0)</div><div>${f3(v0.auc)}</div><div>best published</div><div>${f3(D.validation_best)}</div><div>acceptance floor</div><div>${D.validation_best != null ? f3(D.validation_best - D.cfg.gate_tolerance) : "–"}</div><div>last decision</div><div>${lastG ? gatePill(lastG) + ` <span class="muted">${esc(lastG.reason)}</span>` : '<span class="muted">no rounds yet</span>'}</div></div></div></div>`;
}
function historyTable(H, d) {
  if (!H.length) return '<p class="muted">No aggregations yet. Round 0 is the base model.</p>';
  return `<table><tr><th>round</th><th>time</th><th>companies (rows · norm · cos · AUC before→after)</th><th class="num">step norm</th><th class="num">AUC before</th><th class="num">AUC after</th><th>validation gate</th><th>model</th></tr>
  ${H.slice().reverse().map(r => `<tr><td>${r.round}${r.forced ? ' <span class="pill warn">forced</span>' : ""}</td><td class="muted">${esc(r.time)}</td>
   <td>${r.clients.map(c => `<div><b>${esc(c.company)}</b> <span class="muted">${fint(c.n_samples)} · ${f3(c.update_norm)} · ${f2(c.cos_to_aggregate)} · ${f3((c.metrics_before || {}).auc)}→${f3((c.metrics_after || {}).auc)}</span> ${flagPills(c.flags)}</div>`).join("")}</td>
   <td class="num">${f3(r.global_step_norm)}</td><td class="num">${f3(r.auc_before)}</td><td class="num">${f3(r.auc_after)}</td>
   <td>${gatePill(r.gate)}</td>
   <td><a href="#" onclick="dl('${d}',${r.round});return false">.npz</a></td></tr>`).join("")}</table>`;
}
async function dl(d, r) {
  const res = await fetch(`/api/admin/domains/${d}/model/${r}`, {headers: {Authorization: "Bearer " + TOKEN}});
  if (!res.ok) return alert("download failed");
  const a = document.createElement("a"); a.href = URL.createObjectURL(await res.blob()); a.download = `${d}_round${r}.npz`; a.click();
}

async function renderCompany(cid) {
  const C = await api("/api/admin/companies/" + encodeURIComponent(cid));
  destroyCharts();
  const U = C.updates_detail;
  $("main").innerHTML = `<div class="top"><div><h1>${esc(C.name)}</h1><div class="sub mono">${esc(C.company_id)}</div><div class="sub">Domain: <a href="#/domain/${C.domain}">${esc(C.domain_title)}</a> · registered ${esc(C.registered)}</div></div>
   <div class="right">${C.portal_url ? `<a class="btn" href="${esc(C.portal_url)}" target="_blank" rel="noopener">Open company portal ↗</a> ` : ""}<button class="ghost" id="rpw">Reset password</button> <button class="danger" id="tog">${C.disabled ? "Enable" : "Disable"} account</button><div id="cMsg"></div></div></div>
  <div class="card mb info-note">Training happens <b>on the company's own machine</b>, in its company portal: sign in → download model → prepare data → train → upload. The host only receives parameter updates and metrics.${C.portal_url ? ` In this demo the portal runs at <a href="${esc(C.portal_url)}" target="_blank" rel="noopener">${esc(C.portal_url)}</a>; the password is in data/demo_credentials.json.` : ""}</div>
  ${kpis([["updates", C.updates], ["rows contributed", fint(C.rows_contributed)], ["domain rounds", C.domain_rounds], ["participation", C.domain_rounds ? Math.round(100 * C.updates / C.domain_rounds) + "%" : "–"], ["last local AUC", f3(C.last_auc_after)], ["flagged updates", C.flags]])}
  <div class="grid g2 mb"><div class="card"><h2>AUC on own held-out data</h2><div class="chart"><canvas id="k1"></canvas></div></div>
   <div class="card"><h2>Update norm and agreement</h2><div class="chart"><canvas id="k2"></canvas></div></div></div>
  <div class="card mb"><h2>Updates</h2><div class="tablewrap">${U.length ? `<table><tr><th>round</th><th>time</th><th class="num">rows</th><th class="num">weight</th><th class="num">norm</th><th class="num">cos</th><th class="num">loss</th><th class="num">epochs / lr</th><th class="num">train s</th><th class="num">AUC before→after</th><th>flags</th></tr>${U.slice().reverse().map(u => `<tr><td>${u.round}</td><td class="muted">${esc(u.submitted)}</td><td class="num">${fint(u.n_samples)}</td><td class="num">${f2(u.weight)}</td><td class="num">${f3(u.update_norm)}</td><td class="num">${f2(u.cos_to_aggregate)}</td><td class="num">${f3(u.train_loss)}</td><td class="num">${u.epochs ?? "–"} / ${u.lr ?? "–"}</td><td class="num">${f2(u.train_seconds)}</td><td class="num">${f3((u.metrics_before || {}).auc)}→${f3((u.metrics_after || {}).auc)}</td><td>${flagPills(u.flags)}${u.dp ? ' <span class="pill info">DP</span>' : ""}</td></tr>`).join("")}</table>` : '<p class="muted">no aggregated updates yet</p>'}</div></div>
  <div class="card"><h2>Activity</h2><div class="feed">${feed(C.events)}</div></div>`;
  const L = U.map(u => "r" + u.round);
  chart("k1", {type: "line", data: {labels: L, datasets: [lineDS("global model (received)", U.map(u => (u.metrics_before || {}).auc), 0), lineDS("after local training", U.map(u => (u.metrics_after || {}).auc), 1)]}, options: {scales: {y: {suggestedMin: .5, suggestedMax: 1}}}});
  chart("k2", {type: "line", data: {labels: L, datasets: [lineDS("update norm", U.map(u => u.update_norm), 0, {yAxisID: "y"}), lineDS("cos to aggregate", U.map(u => u.cos_to_aggregate), 2, {yAxisID: "y1"})]}, options: {scales: {y: {beginAtZero: true, position: "left"}, y1: {min: -1, max: 1, position: "right", grid: {drawOnChartArea: false}}}}});
  $("rpw").onclick = async () => { if (!confirm("Issue a new password? The old one stops working.")) return; const r = await api(`/api/admin/companies/${cid}/reset-password`, {method: "POST"}); $("cMsg").innerHTML = `<div class="cred">New password for <b>${esc(cid)}</b>: <span class="mono">${esc(r.password)}</span><br><span class="muted">Shown once.</span></div>`; };
  $("tog").onclick = async () => { await api(`/api/admin/companies/${cid}/toggle`, {method: "POST"}); render(); };
}

async function renderCompanies(fresh) {
  if (!fresh && $("regName")) { const tbl = $("compTable"); if (tbl) tbl.innerHTML = companyTable(OV.companies, true); return; }
  destroyCharts();
  $("main").innerHTML = `<div class="top"><div><h1>Companies</h1><div class="sub">Register a company into a domain. It logs in with these credentials and receives that domain's model.</div></div></div>
  <div class="card mb"><h2>Register a company</h2><div class="row"><div class="field"><label>Company name</label><input id="regName" placeholder="e.g. Nordic Labs"></div>
   <div class="field"><label>Domain</label><select id="regDom">${Object.entries(OV.domains).map(([d, x]) => `<option value="${d}">${esc(x.title)}</option>`).join("")}</select></div>
   <div class="field"><label>Company id (optional)</label><input id="regId" placeholder="auto from name"></div><button id="regBtn">Register</button></div><div id="regMsg"></div></div>
  <div class="card"><h2>All companies</h2><div class="tablewrap" id="compTable">${companyTable(OV.companies, true)}</div></div>`;
  $("regBtn").onclick = async () => {
    try {
      const r = await api("/api/admin/companies", {method: "POST", body: JSON.stringify({name: $("regName").value, domain: $("regDom").value, company_id: $("regId").value || null})});
      $("regMsg").innerHTML = `<div class="cred">Registered <b>${esc(r.company_id)}</b> in <b>${esc(r.domain)}</b>. Password: <span class="mono">${esc(r.password)}</span><br><span class="muted">Shown once. Give both to the company; only a salted hash is stored.</span></div>`;
      $("regName").value = $("regId").value = ""; await sidebar(); $("compTable").innerHTML = companyTable(OV.companies, true);
    } catch (e) { $("regMsg").innerHTML = `<div class="msg err">${esc(e.message)}</div>`; }
  };
}

function start() {
  $("login").style.display = "none"; $("app").style.display = "";
  render(); clearInterval(timer); timer = setInterval(() => { if (!document.hidden) render(); }, 4000);
}
window.addEventListener("hashchange", render);
if (TOKEN) start(); else $("login").style.display = "";
