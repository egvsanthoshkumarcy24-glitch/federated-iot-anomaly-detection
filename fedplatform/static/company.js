// Company portal: sign in -> download model -> prepare data -> train locally -> upload delta.
const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const f3 = v => v == null || Number.isNaN(v) ? "–" : Number(v).toFixed(3);
const fint = v => v == null ? "–" : Number(v).toLocaleString();
const C = {};
let S = null, lastJobKey = null;
const OPEN = {};                     // steps the user expanded / collapsed by hand
const STEPS = [["s1", "Sign in", "connect to the host"], ["s2", "Get the model", "download the domain model"], ["s3", "Prepare data", "featurize your files"],
               ["s4", "Train locally", "on this machine"], ["s5", "Upload update", "weights only"]];
document.querySelectorAll(".stepcard .sh").forEach(h => h.onclick = () => { const id = h.parentElement.id; OPEN[id] = h.parentElement.classList.contains("collapsed"); render(); });
function goStep(id) { OPEN[id] = true; render(); $(id).scrollIntoView({behavior: "smooth", block: "start"}); }

async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} : {method: "POST", headers: {"content-type": "application/json"}, body: JSON.stringify(body)});
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.detail || r.statusText);
  return j;
}
const msg = (id, text, kind = "ok") => $(id).innerHTML = text ? `<div class="msg ${kind}">${text}</div>` : "";

function mkChart(id, cfg) {
  if (C[id]) { C[id].data = cfg.data; if (cfg.options) Object.assign(C[id].options, cfg.options); C[id].update("none"); return; }
  cfg.options = Object.assign({responsive: true, maintainAspectRatio: false, animation: false, plugins: {legend: {labels: {boxWidth: 10, font: {size: 11}}}}}, cfg.options || {});
  C[id] = new Chart($(id), cfg);
}

$("loginBtn").onclick = async () => {
  try {
    const me = await api("/api/login", {server: $("srv").value, company_id: $("cid").value, password: $("pw").value});
    msg("m1", `Signed in as <b>${esc(me.name)}</b> · domain <b>${esc(me.domain_info.title)}</b> · global model at round ${me.round}`); refresh();
  } catch (e) { msg("m1", esc(e.message), "err"); }
};
$("pw").addEventListener("keydown", e => { if (e.key === "Enter") $("loginBtn").click(); });
$("dlBtn").onclick = () => job("/api/model/download", "m2");
$("prepBtn").onclick = () => job("/api/data/prepare", "m3");
$("prepForce").onclick = () => job("/api/data/prepare?force=true", "m3");
$("lr").oninput = $("ep").oninput = $("mu").oninput = e => { e.target.dataset.touched = "1"; };
$("trainBtn").onclick = () => job("/api/train", "m4", {epochs: +$("ep").value, lr: +$("lr").value, mu: +$("mu").value, dp_clip: $("clip").value ? +$("clip").value : null, dp_noise: +$("noise").value});
$("upBtn").onclick = async () => {
  try {
    const r = await api("/api/upload", {});
    msg("m5", r.aggregated ? `Accepted. Enough companies have submitted: the host aggregated <b>round ${r.new_round}</b>. Download the new model to continue.`
      : `Accepted (update norm ${f3(r.update_norm)}${r.clipped ? ", clipped by the host" : ""}). Waiting for other companies: ${r.pending} of ${r.min_clients} updates for this round.`, "ok");
    refresh();
  } catch (e) { msg("m5", esc(e.message), "err"); }
};
async function job(path, box, body) {
  try { await api(path, body ?? {}); msg(box, "working…", "info"); refresh(); } catch (e) { msg(box, esc(e.message), "err"); }
}

function metricRow(name, m) {
  return `<tr><td>${name}</td><td class="num">${f3(m?.auc)}</td><td class="num">${f3(m?.pr_auc)}</td><td class="num">${f3(m?.recall)}</td><td class="num">${f3(m?.fpr)}</td><td class="num">${f3(m?.normal_error)}</td></tr>`;
}

function render() {
  const s = S, info = s.company, me = s.me;
  $("cname").textContent = info.name;
  $("avatar").textContent = info.name.split(/\s+/).map(w => w[0]).slice(0, 2).join("").toUpperCase();
  document.title = info.name + " · company portal";
  $("cdomain").innerHTML = `<span class="mono">${esc(info.company_id)}</span> · domain <b>${esc(me ? me.domain_info.title : info.domain)}</b>`;
  if (!$("cid").value) $("cid").value = info.company_id;
  $("conn").innerHTML = s.logged_in ? `<span class="pill ok">● connected</span><div class="muted" style="margin-top:3px">${esc(s.server)}</div>` : '<span class="pill">not connected</span>';
  const j = s.job, busy = j && j.status === "running";
  const fresh = !!(s.global && (!me || s.global.round === me.round));          // holding the current global model
  const trainedNow = !!(s.trained && s.global && s.trained.round === s.global.round);
  const done = {s1: s.logged_in, s2: s.logged_in && fresh, s3: !!s.data, s4: trainedNow, s5: !!(trainedNow && s.trained.uploaded)};
  const now = Object.keys(done).find(k => !done[k]);
  const sum = {
    s1: s.logged_in ? `signed in to ${esc(s.server)}` : "",
    s2: s.global ? `holding round ${s.global.round}${!fresh ? ` · <span class="down">round ${me.round} available</span>` : ""}` : "",
    s3: s.data ? `${fint(s.data.train_rows)} training rows · ${fint(s.data.test_rows)} test rows` : "",
    s4: s.trained ? `AUC ${f3(s.before && s.before.auc)} → ${f3(s.trained.after && s.trained.after.auc)}${trainedNow ? "" : " (older round)"}` : "",
    s5: s.trained && s.trained.uploaded ? (me && me.submitted_this_round ? `uploaded · waiting for ${me.min_clients - me.pending} more` : "uploaded") : ""};
  $("stepper").innerHTML = `<h3 style="padding:2px 6px 6px">This round</h3>` + STEPS.map(([k, t, d], i) => `<div class="st ${done[k] ? "done" : k === now ? "now" : ""}" onclick="goStep('${k}')"><div class="n">${done[k] ? "✓" : i + 1}</div><div class="tx"><b>${t}</b><span>${done[k] ? "done" : k === now ? "next: " + d : d}</span></div></div>`).join("")
    + (me ? `<div class="small muted" style="padding:10px 6px 2px;border-top:1px solid var(--line2);margin-top:6px">Global round <b>${me.round}</b> · ${me.pending} of ${me.min_clients} companies submitted</div>` : "");
  STEPS.forEach(([k]) => {
    const el = $(k), keepOpen = k === "s4" && now === "s5";
    el.classList.toggle("done", !!done[k]); el.classList.toggle("now", k === now);
    const auto = k === now || keepOpen ? false : true;
    el.classList.toggle("collapsed", OPEN[k] === undefined ? auto : !OPEN[k]);
    $("sum" + k.slice(1)).innerHTML = (sum[k] || (k === now ? '<span class="pill info">current step</span>' : "")) + ' <span class="chev">▼</span>';
  });
  $("dlBtn").disabled = !s.logged_in || busy;
  $("prepBtn").disabled = $("prepForce").disabled = busy;
  $("trainBtn").disabled = !(s.global && s.data) || busy;
  $("upBtn").disabled = !(s.trained && !s.trained.uploaded && s.logged_in) || busy;
  $("folder").innerHTML = `Entities in this company's folder: ${(info.entities || []).length} (${esc((info.entities || []).slice(0, 8).join(", "))}${(info.entities || []).length > 8 ? ", …" : ""})`;

  if (me) {
    const sub = me.submitted_this_round;
    $("fed").innerHTML = `<div class="kv"><div>domain</div><div>${esc(me.domain_info.title)}</div><div>dataset</div><div><a href="${esc(me.domain_info.dataset_url)}" target="_blank" rel="noopener">${esc(me.domain_info.dataset)}</a></div>
      <div>global model</div><div>round <b>${me.round}</b> ${me.round === 0 ? '<span class="pill ok">base model</span>' : ""}</div><div>members</div><div>${me.members} companies</div>
      <div>this round</div><div>${me.pending} of ${me.min_clients} updates ${sub ? '<span class="pill info">you submitted</span>' : ""}</div>
      ${s.global && s.global.round !== me.round ? `<div></div><div><span class="pill warn">new global model available: download round ${me.round}</span></div>` : ""}</div>`;
  }
  if (s.global) {
    const c = s.global.card || {}, t = c.training || {}, o = c.overfitting_check || {};
    const rl = c.recommended_local;
    if (rl && !$("lr").dataset.touched) { $("lr").value = rl.lr; $("ep").value = rl.epochs; $("mu").value = rl.mu ?? 0; }
    $("recNote").innerHTML = rl ? `Recommended for this domain: <b>${rl.epochs} epoch(s), learning rate ${rl.lr}${rl.mu ? `, FedProx μ ${rl.mu}` : ""}</b> — tuned by the platform so that merged rounds do not lower detection. You can change them.` : "Using default local-training settings.";
    $("card").innerHTML = `<h3>Model you hold: round ${s.global.round}</h3>${s.global.last_round_gate && !s.global.last_round_gate.accepted ? `<div class="msg warn">The host's validation gate rejected the last aggregated update, so this round keeps the previous model. ${esc(s.global.last_round_gate.reason)}</div>` : ""}<div class="kv"><div>origin</div><div>${esc(s.global.round === 0 ? s.global.init : "federated (FedAvg of companies' updates)")}</div>
      <div>architecture</div><div>${esc(c.architecture || "–")}</div><div>input</div><div>${c.input_dim || "–"} features · ${esc(c.window || "")}</div>
      <div>base trained on</div><div>${fint((c.trained_on || {}).train_rows)} platform rows, best epoch ${t.best_epoch ?? "–"} of ${t.epochs_run ?? "–"}</div>
      <div>base train / val error</div><div>${f3(o.train_error)} / ${f3(o.val_error)}</div><div>anomaly means</div><div>${esc(c.anomaly_definition || "–")}</div></div>`;
  }
  if (s.data) {
    const d = s.data;
    $("dsum").innerHTML = `<div class="kv"><div>source</div><div>${esc(d.source)} (${d.seconds}s, ${d.raw_files} raw files, ${(d.raw_bytes / 1e6).toFixed(1)} MB)</div>
      <div>training rows (normal)</div><div>${fint(d.train_rows)}</div><div>validation rows (normal)</div><div>${fint(d.val_rows)} (sets your alert threshold)</div>
      <div>held-out test rows</div><div>${fint(d.test_rows)} (${fint(d.test_anomalies)} anomalous)</div><div>anomaly types</div><div>${Object.entries(d.anomaly_types || {}).map(([k, v]) => `${esc(k)} ${v}`).join(", ") || "–"}</div>
      <div>split</div><div>${esc(d.split || "")}</div>${d.test_labels ? `<div>test labels</div><div>${esc(d.test_labels)}</div>` : ""}</div>`;
  }
  // job messages
  if (j) {
    const key = j.kind + j.started + j.status;
    const box = {download: "m2", prepare: "m3", train: "m4"}[j.kind];
    if (j.status === "running") msg(box, `<span class="spin"></span> ${j.kind} running… ${j.kind === "train" && j.progress.length ? `epoch ${j.progress.length}, loss ${f3(j.progress[j.progress.length - 1].loss)}` : ""}`, "info");
    else if (key !== lastJobKey) {
      if (j.status === "error") msg(box, esc(j.error), "err");
      else msg(box, {download: "Model downloaded and evaluated on your held-out data.", prepare: "Local data ready.", train: `Local training done in ${j.seconds}s. Compare below, then upload.`}[j.kind]);
    }
    lastJobKey = key;
    if (j.kind === "train") mkChart("cLoss", {type: "line", data: {labels: j.progress.map(p => p.epoch), datasets: [{label: "reconstruction loss", data: j.progress.map(p => p.loss), borderColor: "#2f6fde", tension: .2}]}});
  }
  const b = s.before, a = s.trained && s.trained.after;
  if (b || a) {
    const tile = (l, k, lowerBetter = false) => { const bv = b && b[k], av = a && a[k]; const dd = bv != null && av != null ? av - bv : null;
      const good = dd == null || Math.abs(dd) < 5e-4 ? "" : (dd > 0) !== lowerBetter ? "up" : "down";
      return `<div class="tile"><div class="l">${l}</div><div class="v">${f3(av ?? bv)}</div><div class="d">${a ? `received ${f3(bv)} · <span class="${good}">${dd == null ? "" : (dd >= 0 ? "+" : "") + dd.toFixed(3)}</span>` : "global model as received"}</div></div>`; };
    $("cmp").innerHTML = `<div class="tiles mb">${tile("AUC", "auc")}${tile("PR-AUC", "pr_auc")}${tile("recall at threshold", "recall")}${tile("false alarm rate", "fpr", true)}</div><table><tr><th>model, on your held-out data</th><th class="num">AUC</th><th class="num">PR-AUC</th><th class="num">recall @ threshold</th><th class="num">false alarm rate</th><th class="num">mean score (normals)</th></tr>
      ${b ? metricRow(`global model (round ${s.global ? s.global.round : "?"}), as received`, b) : ""}${a ? metricRow("after local training", a) : ""}</table>
      <div class="sub mt" style="font-size:12px">Threshold = 99th percentile of your own validation error. ${a && a.recall_by_type ? "Recall by anomaly type after training: " + Object.entries(a.recall_by_type).map(([k, v]) => `${esc(k)} ${f3(v)}`).join(", ") : ""}</div>`;
    const ds = [];
    if (b && b.roc) ds.push({label: "global model", data: b.roc.fpr.map((x, i) => ({x, y: b.roc.tpr[i]})), borderColor: "#9aa1ab", pointRadius: 0, showLine: true});
    if (a && a.roc) ds.push({label: "after local training", data: a.roc.fpr.map((x, i) => ({x, y: a.roc.tpr[i]})), borderColor: "#2f6fde", pointRadius: 0, showLine: true});
    if (ds.length) mkChart("cRoc", {type: "scatter", data: {datasets: ds}, options: {scales: {x: {min: 0, max: 1, title: {display: true, text: "false positive rate"}}, y: {min: 0, max: 1, title: {display: true, text: "true positive rate"}}}}});
    const h = (a || b).hist;
    if (h) mkChart("cHist", {type: "bar", data: {labels: h.edges.slice(0, -1).map(e => e.toFixed(1)), datasets: [{label: "normal", data: h.normal, backgroundColor: "#2f6fde88"}, {label: "anomaly", data: h.anomaly, backgroundColor: "#d4436b99"}]},
      options: {scales: {x: {title: {display: true, text: "log10 anomaly score (" + (a ? "after training" : "global model") + ")"}, ticks: {maxTicksLimit: 8}}, y: {type: "logarithmic"}}}});
  }
  const t = s.trained;
  $("send").innerHTML = t ? `<div class="kv"><div>what is sent</div><div>weight delta (${f3(t.delta_norm)} L2 norm${t.params.dp_clip ? `, DP clip ${t.params.dp_clip}, noise ×${t.params.dp_noise}` : ""}), training row count ${fint(s.data && s.data.train_rows)}, AUC / PR-AUC / recall / FPR before and after</div>
      <div>never sent</div><div>raw files, features, labels, scaler, threshold, individual scores</div><div>trained on</div><div>global round ${t.round} · ${t.params.epochs} epochs · lr ${t.params.lr}${t.params.mu ? " · FedProx μ " + t.params.mu : ""}</div>
      <div>status</div><div>${t.uploaded ? '<span class="pill ok">uploaded</span>' : '<span class="pill warn">not uploaded yet</span>'}</div></div>` : "Train first.";
  $("log").innerHTML = s.log.length ? `<table><tr><th>round</th><th>time</th><th class="num">AUC before→after</th><th class="num">delta norm</th><th>host</th></tr>${s.log.slice().reverse().map(l => `<tr><td>${l.round}</td><td class="muted">${esc(l.time)}</td><td class="num">${f3(l.before.auc)}→${f3(l.after.auc)}</td><td class="num">${f3(l.delta_norm)}</td><td>${l.server.aggregated ? `aggregated → round ${l.server.new_round}` : `waiting (${l.server.pending}/${l.server.min_clients})`}</td></tr>`).join("")}</table>` : '<p class="muted">no uploads yet</p>';
  $("noRounds").style.display = me && me.my_updates.length ? "none" : "";
  $("cHist2").parentElement.style.display = me && me.my_updates.length ? "" : "none";
  if (me && me.my_updates.length) {
    const U = me.my_updates;
    mkChart("cHist2", {type: "line", data: {labels: U.map(u => "r" + u.round), datasets: [
      {label: "global model AUC (received)", data: U.map(u => (u.metrics_before || {}).auc ?? null), borderColor: "#9aa1ab", tension: .2},
      {label: "after my local training", data: U.map(u => (u.metrics_after || {}).auc ?? null), borderColor: "#2f6fde", tension: .2},
      {label: "my FedAvg weight", data: U.map(u => u.weight), borderColor: "#1f9d6b", borderDash: [5, 4], tension: .2}]}, options: {scales: {y: {suggestedMin: 0, suggestedMax: 1}}}});
  }
}

async function refresh() {
  try { S = await api("/api/state"); render(); } catch (e) { console.error(e); }
}
setInterval(() => { if (!document.hidden) refresh(); }, 1500);
refresh();
