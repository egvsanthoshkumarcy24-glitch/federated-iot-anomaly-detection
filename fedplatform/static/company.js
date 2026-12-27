// Company portal: sign in -> download model -> prepare data -> train locally -> upload delta.
const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const f3 = v => v == null || Number.isNaN(v) ? "–" : Number(v).toFixed(3);
const fint = v => v == null ? "–" : Number(v).toLocaleString();
const C = {};
let S = null, lastJobKey = null, prevDone = null, prevRound = null, prevTiles = {};
// only touch the DOM when the markup really changed, so running animations and hover states are not restarted every poll
const setHTML = (id, html) => { const el = typeof id === "string" ? $(id) : id; if (el && el._h !== html) { el._h = html; el.innerHTML = html; return true; } return false; };
const OPEN = {};                     // steps the user expanded / collapsed by hand
const plain = n => String(n).replace(/\s*\(synthetic\)\s*$/i, "");
const STEPS = [["s2", "Get the model", "download the domain model"], ["s3", "Prepare data", "featurize your files"],
               ["s4", "Train locally", "on this machine"], ["s5", "Upload update", "weights only"]];
document.querySelectorAll(".stepcard .sh").forEach(h => h.onclick = () => { const id = h.parentElement.id; OPEN[id] = h.parentElement.classList.contains("collapsed"); render(); });
function goStep(id) { OPEN[id] = true; render(); $(id).scrollIntoView({behavior: "smooth", block: "start"}); }

// FastAPI errors: `detail` is a string, or a list of validation errors ({loc, msg}) for 422 responses.
const errText = (j, fallback) => { const d = j && j.detail; if (!d) return fallback; if (typeof d === "string") return d;
  if (Array.isArray(d)) return d.map(e => { const f = Array.isArray(e.loc) ? e.loc[e.loc.length - 1] : ""; return f && f !== "body" ? `${String(f).replace(/_/g, " ")}: ${e.msg}` : e.msg; }).join(" · ");
  return fallback; };
async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} : {method: "POST", headers: {"content-type": "application/json"}, body: JSON.stringify(body)});
  const j = await r.json().catch(() => ({}));
  if (r.status === 401 && S) showLogin("Your session ended. Please sign in again.", "err");
  if (!r.ok) throw new Error(errText(j, r.statusText || "request failed"));
  return j;
}
const msg = (id, text, kind = "ok") => setHTML(id, text ? `<div class="msg ${kind}">${text}</div>` : "");

function mkChart(id, cfg) {
  if (C[id]) { C[id].data = cfg.data; if (cfg.options) Object.assign(C[id].options, cfg.options); C[id].update(id === "cLoss" ? undefined : "none"); return; }
  cfg.options = Object.assign({responsive: true, maintainAspectRatio: false, animation: {duration: 700, easing: "easeOutQuart"}, plugins: {legend: {labels: {boxWidth: 10, font: {size: 11}}}}}, cfg.options || {});
  C[id] = new Chart($(id), cfg);
}

// ---------- sign-in: here, or handed over from the host's sign-in page (#handoff=one-time code) ----------
let timer = null;
function showLogin(note = "", kind = "info") {
  Tour.end(); clearInterval(timer); timer = null; S = null;
  $("app").style.display = "none"; $("login").style.display = ""; msg("m1", note, kind);
}
function showApp() {
  $("login").style.display = "none"; $("app").style.display = ""; msg("m1", ""); $("pw").value = "";
  document.querySelector(".portal").classList.add("enter");
  document.querySelectorAll(".portal .card").forEach((el, i) => el.style.setProperty("--i", i));
  clearInterval(timer); timer = setInterval(() => { if (!document.hidden) refresh(); }, 1500);
  return refresh().then(() => { setTimeout(() => guide(false), 900); });
}
$("loginForm").onsubmit = async ev => {
  ev.preventDefault(); $("loginBtn").disabled = true;
  try { await api("/api/login", {server: $("srv").value, company_id: $("cid").value, password: $("pw").value}); await showApp(); }
  catch (e) { msg("m1", esc(e.message), "err"); }
  $("loginBtn").disabled = false;
};
$("logoutBtn").onclick = async () => { try { await api("/api/logout", {}); } catch (e) { /* already signed out */ } showLogin("You are signed out."); };
// ---------- first-visit guide ----------
function guide(force) {
  if (!S) return;
  const name = esc(plain(S.company.name)), steps = [
    {title: `Welcome, ${name}`, text: "This portal trains a shared fault-detection model on your data. It runs on your machine, so your data stays here."},
    {sel: "#auto", title: "Easiest way: Autopilot", text: "One click runs a whole round: it prepares your data, picks the training settings, trains and sends the update. Switch on \"Join every new round\" to stop thinking about it."},
    {sel: "#stepper", title: "Or go step by step", text: "The same round in four steps, in case you want to look at each one. The highlighted step is what comes next."},
    {sel: "#linkCard", title: "What leaves your machine", text: "Only the weight update, your row count and summary scores. This picture shows where your update is in the current round."},
    {sel: "#roundsCard", title: "See what you gain", text: "After each round you can compare the shared model with your own training here.", action: S.auto && !S.auto.enabled && !(S.me && S.me.submitted_this_round) ? ["Run my first round", () => { scrollTo({top: 0, behavior: "smooth"}); autopilot(true, 1); }] : null}];
  Tour[force ? "start" : "first"](steps, "tour:" + S.company.company_id);
}
$("guideBtn").onclick = () => guide(true);

async function boot() {
  const code = (location.hash.match(/^#handoff=(.+)$/) || [])[1];
  if (code) history.replaceState(null, "", location.pathname);          // one-time code: keep it out of the history
  let note = "", s;
  try { s = await api("/api/session"); } catch (e) { return showLogin("This portal is not answering. Is the company app running?", "err"); }
  $("loginName").textContent = plain(s.company.name); $("cid").value = s.company.company_id; $("srv").value = s.server;
  document.title = plain(s.company.name) + " · company portal";
  if (code) { try { await api("/api/handoff", {code}); return showApp(); } catch (e) { note = e.message; } }
  if (s.signed_in) return showApp();
  showLogin(esc(note), "err");
}
$("dlBtn").onclick = () => job("/api/model/download", "m2");
$("prepBtn").onclick = () => job("/api/data/prepare", "m3");
$("prepForce").onclick = () => job("/api/data/prepare?force=true", "m3");
$("lr").oninput = $("ep").oninput = $("mu").oninput = e => { e.target.dataset.touched = "1"; };
$("trainBtn").onclick = () => job("/api/train", "m4", {epochs: +$("ep").value, lr: +$("lr").value, mu: +$("mu").value});
$("privBtn").onclick = async () => {
  const on = S.privacy && S.privacy.enabled; $("privBtn").disabled = true; msg("privMsg", "");
  try { await api("/api/privacy", {enabled: !on, epsilon: +$("eps").value, rounds: +$("privRounds").value}); } catch (e) { msg("privMsg", esc(e.message), "err"); }
  refresh();
};
function renderPrivacy(s, busy) {
  const p = s.privacy, used = p.rounds_done > 0 || p.spent > 0, pct = p.epsilon ? Math.min(100, 100 * p.spent / p.epsilon) : 0;
  $("privBtn").textContent = p.enabled ? "Turn off" : "Turn on"; $("privBtn").disabled = busy || (!p.enabled && !(p.ready && p.available));
  document.querySelectorAll("#privCtl .field").forEach(f => f.style.display = p.enabled ? "none" : "");
  setHTML("privText", p.enabled ? "Noise is added while training. This limits how much anyone can learn about a single row of your data from what is sent. Scores and loss are not sent."
    : !p.ready ? "Limits what the model you send can reveal about any single row of your data. Get the model and prepare your data first."
    : !p.available ? "Not available: the host has no public reference values for this domain."
    : "Limits what the model you send can reveal about any single row of your data, at some cost in what the others learn from you.");
  setHTML("privMeter", p.enabled || used ? `<div class="bar mt"><div style="width:${pct}%"></div></div><div class="row small mt" style="justify-content:space-between"><span>Budget used: <b>ε ${f3(p.spent)}</b> of ${p.epsilon} (δ ${p.delta})</span><span class="muted">${p.rounds_done} protected round${p.rounds_done === 1 ? "" : "s"}${p.enabled && p.rounds_left != null ? ` · ${p.rounds_left} left` : ""}</span></div>
    ${p.enabled && p.rounds_left === 0 ? '<div class="msg warn">The budget is used up. Protected training is blocked. A higher limit would weaken the protection you had chosen.</div>' : ""}
    ${p.unprotected ? `<div class="msg warn">${p.unprotected} update${p.unprotected === 1 ? " was" : "s were"} sent without protection. The budget does not cover ${p.unprotected === 1 ? "it" : "them"}.</div>` : ""}` : "");
}
$("upBtn").onclick = async () => {
  try {
    const fl = $("flight"); fl.classList.remove("go", "landed"); void fl.offsetWidth; fl.classList.add("go");
    const r = await api("/api/upload", {});
    await new Promise(res => setTimeout(res, 1500));
    fl.classList.add("landed"); setTimeout(() => fl.classList.remove("go"), 1200);
    if (r.secure) { msg("m5", ""); return refresh(); }
    if (r.aggregated) { Motion.confetti(); Motion.toast(`<b>Round ${r.new_round} merged</b>`, "ok", "Σ", "your update completed the round"); prevRound = r.new_round; }
    else Motion.toast("<b>Update delivered</b>", "ok", "⬆", `${r.pending} of ${r.min_clients} updates for this round`);
    msg("m5", r.aggregated ? `Accepted. Enough companies have submitted: the host aggregated <b>round ${r.new_round}</b>. Download the new model to continue.`
      : `Accepted (update norm ${f3(r.update_norm)}${r.clipped ? ", clipped by the host" : ""}). Waiting for other companies: ${r.pending} of ${r.min_clients} updates for this round.`, "ok");
    refresh();
  } catch (e) { $("flight").classList.remove("go"); msg("m5", esc(e.message), "err"); }
};
$("trainAuto").onclick = () => job("/api/train", "m4", {auto: true});
async function autopilot(enabled, rounds) {
  try { await api("/api/autopilot", {enabled, rounds}); setHTML("apMsg", ""); } catch (e) { msg("apMsg", esc(e.message), "err"); }
  refresh();
}
$("apOnce").onclick = () => autopilot(true, 1);
$("apOn").onchange = e => autopilot(e.target.checked, null);
const setting = c => `${c.epochs} epoch${c.epochs === 1 ? "" : "s"}, learning rate ${+Number(c.lr).toPrecision(3)}${c.mu ? `, FedProx μ ${c.mu}` : ""}`;
const AP_STAGES = [["preparing", "Prepare data"], ["downloading", "Get model"], ["training", "Choose settings and train"], ["uploading", "Send update"]];
function renderAuto(s) {
  const a = s.auto || {}, every = a.enabled && !a.rounds, at = AP_STAGES.findIndex(x => x[0] === a.stage), working = at >= 0;
  $("apOnce").disabled = !s.logged_in || a.enabled || !!(s.me && s.me.submitted_this_round && !(s.me.secure && !s.secure));
  $("apOn").disabled = !s.logged_in; if (document.activeElement !== $("apOn") || !a.enabled) $("apOn").checked = every;
  $("auto").classList.toggle("on", !!a.enabled);
  const tune = s.job && s.job.status === "running" && s.job.stage === "tuning" && s.job.tuning;
  setHTML("apText", !s.logged_in ? "Not connected to the host."
    : tune ? `Comparing settings on your data: ${tune.at} of ${tune.of}` : a.message ? esc(a.message) + (every && a.done ? ` · ${a.done} round${a.done === 1 ? "" : "s"} done` : "")
    : s.me && s.me.submitted_this_round ? "Your update for this round is already in." : "Prepares your data, gets the model, picks the training settings, trains and sends the update.");
  const finished = a.stage === "finished" || (a.enabled && a.stage === "waiting" && s.me && s.me.submitted_this_round);
  setHTML("apSteps", a.enabled || finished ? AP_STAGES.map(([, t], i) => `<li class="${finished || (working && i < at) ? "done" : i === at ? "now" : ""}">${t}</li>`).join("") : "");
  if (a.error) msg("apMsg", esc(a.error), "err");
}
async function job(path, box, body) {
  try { await api(path, body ?? {}); msg(box, "working…", "info"); refresh(); } catch (e) { msg(box, esc(e.message), "err"); }
}

function metricRow(name, m) {
  return `<tr><td>${name}</td><td class="num">${f3(m?.auc)}</td><td class="num">${f3(m?.pr_auc)}</td><td class="num">${f3(m?.recall)}</td><td class="num">${f3(m?.fpr)}</td><td class="num">${f3(m?.normal_error)}</td></tr>`;
}

function render() {
  const s = S, info = s.company, me = s.me;
  $("cname").innerHTML = esc(plain(info.name)) + (info.synthetic ? ' <span class="pill warn">synthetic</span>' : "");
  $("avatar").textContent = plain(info.name).split(/\s+/).map(w => w[0]).slice(0, 2).join("").toUpperCase();
  $("cdomain").innerHTML = `<span class="mono">${esc(info.company_id)}</span> · domain <b>${esc(me ? me.domain_info.title : info.domain)}</b>`;
  $("conn").innerHTML = s.logged_in ? `<span class="pill ok">connected</span><div class="muted" style="margin-top:3px">${esc(s.server)}</div>` : '<span class="pill">not connected</span>';
  const j = s.job, busy = j && j.status === "running";
  const fresh = !!(s.global && (!me || s.global.round === me.round));          // holding the current global model
  const trainedNow = !!(s.trained && s.global && s.trained.round === s.global.round);
  const done = {s2: s.logged_in && fresh, s3: !!s.data, s4: trainedNow, s5: !!(trainedNow && s.trained.uploaded)};
  const now = Object.keys(done).find(k => !done[k]);
  const sum = {
    s2: s.global ? `holding round ${s.global.round}${!fresh ? ` · <span class="down">round ${me.round} available</span>` : ""}` : "",
    s3: s.data ? `${fint(s.data.train_rows)} training rows · ${fint(s.data.test_rows)} test rows` : "",
    s4: s.trained ? `AUC ${f3(s.before && s.before.auc)} → ${f3(s.trained.after && s.trained.after.auc)}${trainedNow ? "" : " (older round)"}` : "",
    s5: s.trained && s.trained.uploaded ? (me && me.submitted_this_round ? `uploaded · waiting for ${me.min_clients - me.pending} more` : "uploaded") : ""};
  const justDone = k => prevDone && done[k] && !prevDone[k];
  if (prevDone) STEPS.forEach(([k, t]) => { if (justDone(k)) Motion.toast(`<b>${t}</b> complete`, "ok", "✓"); });
  setHTML("stepper", `<h3 style="padding:2px 6px 6px">This round</h3>` + STEPS.map(([k, t, d], i) => `<div class="st ${done[k] ? "done" : k === now ? "now" : ""}${justDone(k) ? " justdone" : ""}" onclick="goStep('${k}')"><div class="n">${done[k] ? "✓" : i + 1}</div><div class="tx"><b>${t}</b><span>${done[k] ? "done" : k === now ? "next: " + d : d}</span></div></div>`).join("")
    + (me ? `<div class="small muted" style="padding:10px 6px 2px;border-top:1px solid var(--line2);margin-top:6px">Global round <b>${me.round}</b> · ${me.pending} of ${me.min_clients} companies submitted</div>` : ""));
  prevDone = done;
  if (me) { if (prevRound != null && me.round > prevRound) { Motion.confetti(); Motion.toast(`<b>Global round ${me.round} published</b>`, "ok", "Σ", "download the new model to take part"); } prevRound = me.round; }
  STEPS.forEach(([k]) => {
    const el = $(k), keepOpen = k === "s4" && now === "s5";
    el.classList.toggle("done", !!done[k]); el.classList.toggle("now", k === now);
    const auto = k === now || keepOpen ? false : true;
    el.classList.toggle("collapsed", OPEN[k] === undefined ? auto : !OPEN[k]);
    setHTML("sum" + k.slice(1), (sum[k] || (k === now ? '<span class="pill info">current step</span>' : "")) +  ' <span class="chev">▼</span>');
  });
  $("dlBtn").disabled = !s.logged_in || busy;
  $("prepBtn").disabled = $("prepForce").disabled = busy;
  $("trainBtn").disabled = $("trainAuto").disabled = !(s.global && s.data) || busy;
  renderAuto(s); renderPrivacy(s, busy);
  $("adv").style.display = s.privacy.enabled ? "none" : ""; $("trainAuto").textContent = s.privacy.enabled ? "Train with privacy protection" : "Train with automatic settings";
  $("trainAuto").nextElementSibling.textContent = s.privacy.enabled ? "Uses the platform's settings: comparing settings on your data would use up budget." : "Settings are chosen on this machine, from your normal data only.";
  $("upBtn").disabled = !(s.trained && !s.trained.uploaded && s.logged_in) || busy;
  setHTML("folder", info.synthetic ? `<span class="pill warn">synthetic demo site</span> Data is generated on this machine in the domain's feature space: normal operation with this site's own sensor behaviour, plus injected faults (spike, drift, stuck sensor, noise burst) in the test set. Batch ${info.synthetic.batch}.` : `Entities in this company's folder: ${(info.entities || []).length} (${esc((info.entities || []).slice(0, 8).join(", "))}${(info.entities || []).length > 8 ? ", …" : ""})`);

  if (me) {
    const sub = me.submitted_this_round;
    setHTML("fed", `<div class="kv"><div>domain</div><div>${esc(me.domain_info.title)}</div><div>dataset</div><div><a href="${esc(me.domain_info.dataset_url)}" target="_blank" rel="noopener">${esc(me.domain_info.dataset)}</a></div>
      <div>global model</div><div>round <b>${me.round}</b> ${me.round === 0 ? '<span class="pill ok">base model</span>' : ""}</div><div>members</div><div>${me.members} companies</div>
      <div>this round</div><div>${me.pending} of ${me.min_clients} updates ${sub ? '<span class="pill info">you submitted</span>' : ""}</div>
      ${s.global && s.global.round !== me.round ? `<div></div><div><span class="pill warn">new global model available: download round ${me.round}</span></div>` : ""}</div>`);
  }
  if (s.global) {
    const c = s.global.card || {}, t = c.training || {}, o = c.overfitting_check || {};
    const rl = info.train_defaults ? {...(c.recommended_local || {}), ...info.train_defaults} : c.recommended_local;
    if (rl && !$("lr").dataset.touched) { $("lr").value = rl.lr; $("ep").value = rl.epochs; $("mu").value = rl.mu ?? 0; }
    setHTML("recNote", rl ? `Recommended for this domain: <b>${rl.epochs} epoch(s), learning rate ${rl.lr}${rl.mu ? `, FedProx μ ${rl.mu}` : ""}</b> — ${info.train_defaults ? "set for this synthetic demo site, which differs from the platform's data" : "tuned by the platform so that merged rounds do not lower detection"}. You can change them.` : "Using default local-training settings.");
    setHTML("card", `<h3>Model you hold: round ${s.global.round}</h3>${s.global.last_round_gate && !s.global.last_round_gate.accepted ? `<div class="msg warn">The host's validation gate rejected the last aggregated update, so this round keeps the previous model. ${esc(s.global.last_round_gate.reason)}</div>` : ""}<div class="kv"><div>origin</div><div>${esc(s.global.round === 0 ? s.global.init : "federated (FedAvg of companies' updates)")}</div>
      <div>architecture</div><div>${esc(c.architecture || "–")}</div>${s.global.personal ? `<div>shared with others</div><div>the encoder only. The decoder is yours: it learns from your data and never leaves this machine</div>` : ""}<div>input</div><div>${c.input_dim || "–"} features · ${esc(c.window || "")}</div>
      <div>base trained on</div><div>${fint((c.trained_on || {}).train_rows)} platform rows, best epoch ${t.best_epoch ?? "–"} of ${t.epochs_run ?? "–"}</div>
      <div>base train / val error</div><div>${f3(o.train_error)} / ${f3(o.val_error)}</div><div>anomaly means</div><div>${esc(c.anomaly_definition || "–")}</div></div>`);
  }
  if (s.data) {
    const d = s.data;
    setHTML("dsum", `<div class="kv"><div>source</div><div>${d.synthetic ? `<span class="pill warn">synthetic</span> ${esc(d.source)} (${d.seconds}s) · a fictional site; press <b>Re-featurize</b> to generate a new batch` : `${esc(d.source)} (${d.seconds}s, ${d.raw_files} raw files, ${(d.raw_bytes / 1e6).toFixed(1)} MB)`}</div>
      <div>training rows (normal)</div><div>${fint(d.train_rows)}</div><div>validation rows (normal)</div><div>${fint(d.val_rows)} (sets your alert threshold)</div>
      <div>held-out test rows</div><div>${fint(d.test_rows)} (${fint(d.test_anomalies)} anomalous)</div><div>anomaly types</div><div>${Object.entries(d.anomaly_types || {}).map(([k, v]) => `${esc(k)} ${v}`).join(", ") || "–"}</div>
      <div>split</div><div>${esc(d.split || "")}</div>${d.test_labels ? `<div>test labels</div><div>${esc(d.test_labels)}</div>` : ""}</div>`);
  }
  // job messages
  if (j) {
    const key = j.kind + j.started + j.status;
    const box = {download: "m2", prepare: "m3", train: "m4", auto: "m4"}[j.kind], training = j.kind === "train" || j.kind === "auto";
    if (j.status === "running") { const tot = Math.max(1, j.epochs || 1), tn = j.stage === "tuning" && j.tuning, pct = tn ? 100 * tn.at / tn.of : training ? Math.min(100, 100 * j.progress.length / tot) : 100;
      setHTML(box, `<div class="msg info"><span class="spin"></span> ${tn ? `Comparing settings on your own data: ${tn.at} of ${tn.of} (${setting(tn.setting)})` : {download: "Downloading the model…", prepare: "Preparing your data…", train: "Training…", auto: "Autopilot is working…"}[j.kind]} ${!tn && training && j.progress.length ? `epoch ${j.progress.length} of ${tot}, loss ${f3(j.progress[j.progress.length - 1].loss)}` : ""}<div class="bar live mt"><div style="width:${training ? Math.max(4, pct) : 100}%"></div></div></div>`); }
    else if (key !== lastJobKey) {
      if (j.status === "error") msg(box, esc(j.error), "err");
      else { if (lastJobKey) Motion.toast({download: "<b>Model downloaded</b>", prepare: "<b>Local data ready</b>", train: "<b>Local training finished</b>", auto: "<b>Autopilot finished this round</b>"}[j.kind], "ok", {download: "⬇", prepare: "▤", train: "⚡", auto: "✓"}[j.kind]); msg(box, {download: "Model downloaded and evaluated on your held-out data.", prepare: "Local data ready.", train: `Local training done in ${j.seconds}s. Compare below, then upload.`, auto: "Autopilot trained and sent your update."}[j.kind]); }
    }
    lastJobKey = key;
    if (training && j.progress.length) mkChart("cLoss", {type: "line", data: {labels: j.progress.map(p => p.epoch), datasets: [{label: "reconstruction loss", data: j.progress.map(p => p.loss), borderColor: Theme.C.green, backgroundColor: Theme.C.green + "1f", fill: true, tension: .35}]}});
  }
  const tu = s.privacy.enabled ? null : s.tuned;
  setHTML("tuned", tu ? `<div class="chosen"><b>Chosen for your site: ${setting(tu)}</b><div class="small muted">${esc(tu.reason.charAt(0).toUpperCase() + tu.reason.slice(1))}.</div>
    ${tu.tried.length ? `<details class="small"><summary>See the ${tu.tried.length} settings compared</summary><table class="mt"><tr><th>setting</th><th class="num">own fault test (AUC)</th></tr>${tu.tried.map(c => `<tr><td>${setting(c)}${c.recommended ? ' <span class="pill">platform default</span>' : ""}${c.epochs === tu.epochs && c.lr === tu.lr && c.mu === tu.mu ? ' <span class="pill ok">chosen</span>' : ""}</td><td class="num">${f3(c.score)}</td></tr>`).join("")}</table>
    <p class="muted">Each setting is tried briefly, then judged on spotting faults added to copies of your own normal data. Your real test labels are not used for this choice.</p></details>` : ""}</div>` : "");
  const b = s.before, a = s.trained && s.trained.after;
  if (b || a) {
    const tile = (l, k, lowerBetter = false) => { const bv = b && b[k], av = a && a[k]; const dd = bv != null && av != null ? av - bv : null;
      const good = dd == null || Math.abs(dd) < 5e-4 ? "" : (dd > 0) !== lowerBetter ? "up" : "down";
      return `<div class="tile"><div class="l">${l}</div><div class="v">${f3(av ?? bv)}</div><div class="d">${a ? `received ${f3(bv)} · <span class="${good}">${dd == null ? "" : (dd >= 0 ? "+" : "") + dd.toFixed(3)}</span>` : "global model as received"}</div></div>`; };
    setHTML("cmp", `<div class="tiles mb">${tile("AUC", "auc")}${tile("PR-AUC", "pr_auc")}${tile("recall at threshold", "recall")}${tile("false alarm rate", "fpr", true)}</div><table><tr><th>model, on your held-out data</th><th class="num">AUC</th><th class="num">PR-AUC</th><th class="num">recall @ threshold</th><th class="num">false alarm rate</th><th class="num">mean score (normals)</th></tr>
      ${b ? metricRow(`global model (round ${s.global ? s.global.round : "?"}), ${s.shared ? "with your own layers" : "as received"}`, b) : ""}${s.shared ? metricRow("shared model alone, without your own layers", s.shared) : ""}${a ? metricRow("after local training", a) : ""}</table>
      <div class="sub mt" style="font-size:12px">Threshold = 99th percentile of your own validation error. ${a && a.recall_by_type ? "Recall by anomaly type after training: " + Object.entries(a.recall_by_type).map(([k, v]) => `${esc(k)} ${f3(v)}`).join(", ") : ""}</div>`);
    document.querySelectorAll("#cmp .tile").forEach(el => { const l = el.querySelector(".l").textContent, v = el.querySelector(".v"), now = v.textContent;
      if (el._seen) return; el._seen = 1; Motion.countUp(v, prevTiles[l] ?? 0, now, 1000); prevTiles[l] = Motion.num(now); });
    const ds = [];
    if (b && b.roc) ds.push({label: "global model", data: b.roc.fpr.map((x, i) => ({x, y: b.roc.tpr[i]})), borderColor: Theme.C.grey, borderDash: [4, 4], pointRadius: 0, showLine: true});
    if (a && a.roc) ds.push({label: "after local training", data: a.roc.fpr.map((x, i) => ({x, y: a.roc.tpr[i]})), borderColor: Theme.C.green, pointRadius: 0, showLine: true});
    if (ds.length) mkChart("cRoc", {type: "scatter", data: {datasets: ds}, options: {scales: {x: {min: 0, max: 1, title: {display: true, text: "false positive rate"}}, y: {min: 0, max: 1, title: {display: true, text: "true positive rate"}}}}});
    const h = (a || b).hist;
    if (h) mkChart("cHist", {type: "bar", data: {labels: h.edges.slice(0, -1).map(e => e.toFixed(1)), datasets: [{label: "normal", data: h.normal, backgroundColor: Theme.C.greenLight + "cc"}, {label: "anomaly", data: h.anomaly, backgroundColor: Theme.C.orange + "bb"}]},
      options: {scales: {x: {title: {display: true, text: "log10 anomaly score (" + (a ? "after training" : "global model") + ")"}, ticks: {maxTicksLimit: 8}}, y: {type: "logarithmic", title: {display: true, text: "rows"}, ticks: {callback: v => Number.isInteger(Math.log10(v)) ? v.toLocaleString() : ""}}}}});
  }
  const t = s.trained;
  setHTML("send", t ? `<div class="kv"><div>what is sent</div><div>weight delta (${f3(t.delta_norm)} L2 norm${t.params.dp_clip ? `, DP clip ${t.params.dp_clip}, noise ×${t.params.dp_noise}` : ""}), training row count ${fint(s.data && s.data.train_rows)}, ${t.private ? `privacy budget used (ε ${f3(t.params.privacy.spent)}). <b>No scores</b>` : s.global && s.global.secure ? "AUC before and after, all masked" : "AUC / PR-AUC / recall / FPR before and after"}</div>
      ${s.global && s.global.secure ? "<div>readable by the host</div><div>only the total of all companies</div>" : ""}<div>never sent</div><div>${s.global && s.global.personal ? "<b>your own layers (the decoder)</b>, " : ""}raw files, features, labels, scaler, threshold, individual scores</div><div>trained on</div><div>global round ${t.round} · ${t.params.epochs} epochs · lr ${t.params.lr}${t.params.mu ? " · FedProx μ " + t.params.mu : ""}</div>
      <div>status</div><div>${t.uploaded ? '<span class="pill ok">uploaded</span>' : '<span class="pill warn">not uploaded yet</span>'}</div></div>` : "Train first.");
  const q = s.secure, sec = s.global && s.global.secure;
  setHTML("secure", !sec ? "" : `<div class="chosen mt"><b>Secure aggregation is on</b><div class="small muted">${!q ? "Your update, row count and scores are masked before they leave this machine. The host can read only the sum of all companies."
    : q.stage === "waiting" ? `Joined. Your masked update is sent as soon as the group is complete: ${q.joined} of ${q.need} companies.` : q.stage === "sent" ? `Your masked update was sent. The host has ${q.sent} of ${q.group.length}.`
    : q.stage === "merged" ? "The group's sum was merged into the shared model." : q.stage === "stopped" ? "Stopped before the group was complete. Press the button below to take part again." : q.stage === "missed" ? "This round was completed without your update." : esc(q.error || "")}</div>
    ${q && q.group.length ? `<details class="small"><summary>Group and key fingerprints</summary><table class="mt"><tr><th>company</th><th>key fingerprint</th></tr>${q.group.map(x => `<tr><td>${esc(plain(x.name))}${x.me ? ' <span class="pill">you</span>' : ""}</td><td class="mono">${esc(x.fingerprint)}</td></tr>`).join("")}</table>
    <p class="muted">To rule out that the host handed out false keys, compare these with the other companies by phone. Everyone must see the same list.</p></details>` : ""}</div>`);
  setHTML("log", s.log.length ? `<table><tr><th>round</th><th>time</th><th class="num">AUC before→after</th><th class="num">delta norm</th><th>host</th></tr>${s.log.slice().reverse().map(l => `<tr><td>${l.round}</td><td class="muted">${esc(l.time)}</td><td class="num">${f3(l.before.auc)}→${f3(l.after.auc)}</td><td class="num">${f3(l.delta_norm)}</td><td>${l.server.aggregated ? `aggregated → round ${l.server.new_round}` : me && me.round > l.round ? `merged → round ${l.round + 1}` : `waiting (${me ? me.pending : l.server.pending}/${me ? me.min_clients : l.server.min_clients})`}</td></tr>`).join("")}</table>` : '<p class="muted">no uploads yet</p>');
  $("noRounds").style.display = me && me.my_updates.length ? "none" : "";
  $("cHist2").parentElement.style.display = me && me.my_updates.length ? "" : "none";
  if (me && me.my_updates.length) {
    const U = me.my_updates;
    mkChart("cHist2", {type: "line", data: {labels: U.map(u => "r" + u.round), datasets: [
      {label: "global model AUC (received)", data: U.map(u => (u.metrics_before || {}).auc ?? null), borderColor: Theme.C.grey, tension: .35},
      {label: "after my local training", data: U.map(u => (u.metrics_after || {}).auc ?? null), borderColor: Theme.C.green, tension: .35},
      {label: "my FedAvg weight", data: U.map(u => u.weight), borderColor: Theme.C.blue, borderDash: [5, 4], tension: .35}]}, options: {scales: {x: {offset: U.length === 1}, y: {suggestedMin: 0, suggestedMax: 1}}}});
  }
}

// Federation link: this machine -> host -> global model (live-demo topology with animated connectors)
let topoSig = "";
function renderTopology(s) {
  const me = s.me, info = s.company, root = $("flow");
  if (!s.logged_in || !me) { if (topoSig !== "out") { topoSig = "out"; root._edges = null; root.innerHTML = '<div class="empty">not signed in</div>'; $("topoSub").textContent = "Sign in to see your place in the current round"; } return; }
  const sent = !!me.submitted_this_round, fresh = !!(s.global && s.global.round === me.round);
  const b = s.before, a = s.trained && s.trained.after, tr = s.trained;
  const sig = JSON.stringify([me.secure, me.round, me.pending, me.min_clients, sent, fresh, s.global && s.global.round, !!s.data, b && b.auc, a && a.auc, tr && tr.uploaded]);
  if (sig === topoSig && root._edges) return;
  topoSig = sig;
  $("topoSub").textContent = sent ? `Your update for round ${me.round} is in: waiting for ${me.min_clients - me.pending} more`
    : !fresh ? `Global round ${me.round} is available: download it to take part` : `Round ${me.round}: ${s.data ? "train locally, then upload" : "prepare your data to take part"}`;
  const I = Theme.icons;
  const mine = Theme.node("me", I.node, plain(info.name), sent ? "Sent" : tr && !tr.uploaded ? "Trained" : s.data ? "Ready" : "No data", sent || (tr && !tr.uploaded) ? "ok" : s.data ? "warn" : "",
    [s.data ? `${fint(s.data.train_rows)} training rows` : "data not prepared", ...(tr ? [`‖Δ‖ ${f3(tr.delta_norm)}`] : [])]);
  const host = Theme.server(me.domain_info.title.split("/")[0].trim(), `Global round ${me.round}`, [["This round", `${me.pending} / ${me.min_clients}`], ["Members", me.members]],
    s.global && s.global.secure ? "Receives a masked update, reads only the sum" : "Receives only the weight update and a row count");
  const model = Theme.node("model", I.model, `Global R${s.global ? s.global.round : me.round}`, fresh ? "Current" : s.global ? "Outdated" : "Not downloaded", fresh ? "ok" : "warn",
    b ? [`AUC ${f3(b.auc)} as received`, ...(a ? [`${f3(a.auc)} after training`] : [])] : ["download to evaluate"]);
  Theme.topology(root, [{title: "This machine", html: mine}, {title: "Federation host", html: host}, {title: "Global model", html: model}], [
    {from: "me", to: "server", tone: sent ? "accent" : "muted", label: "Update"},
    {from: "server", to: "model", tone: "accent", label: fresh ? "Global" : `New R${me.round}`}]);   // a newer model is waiting: show it flowing to you
}

async function refresh() {
  try { S = await api("/api/state"); if ($("app").style.display === "none") return; render(); renderTopology(S); } catch (e) { console.error(e); }
}
boot();
