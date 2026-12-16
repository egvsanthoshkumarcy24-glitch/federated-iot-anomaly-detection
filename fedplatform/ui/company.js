/* Company local node: connect -> load + map CSV -> run federated rounds. Everything stays on this machine
   except the weight delta and row count that /api/round sends to the coordinator. */
const $ = (s) => document.querySelector(s);
const { esc, num, pct, fix, errorText, statBar, splitBar, drawLineChart, drawConnectors, COLORS, ICONS } = window.UI;
const BLUE = '#3d7ea6';
const PRETTY = { cold_chain: 'Cold chain', manufacturing: 'Manufacturing', universal: 'Universal (mixed domains)', iot_nbaiot: 'IoT · N-BaIoT' };

let INFO = null;   // cohort info from /api/connect or /api/state
let UP = null;     // last CSV read (columns, suggested mapping)
let STATE = null;  // last /api/state
let FED_ROUND = null; // live global round of our cohort (from /api/federation)
let FED = null;       // last /api/federation answer ({round, submitted_this_round}) or {error}

async function api(path, body, raw) {
  const opts = raw ? { method: 'POST', body: raw }
    : body === undefined ? {} : { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) };
  const r = await fetch(path, opts);
  let j = {};
  try { j = await r.json(); } catch (_) { /* non-JSON error page */ }
  if (!r.ok) throw new Error(errorText(j, r.statusText || 'Request failed'));
  return j;
}

function toast(text, type = 'info') {
  const el = $('#toast');
  el.textContent = text;
  el.className = `toast show ${type === 'error' ? 'error' : ''}`;
  clearTimeout(toast.t);
  toast.t = setTimeout(() => { el.className = 'toast'; }, 3600);
}

function msg(id, text, isError = false) {
  const el = $(id);
  el.textContent = text || '';
  el.classList.toggle('error-text', !!isError);
}

async function busy(btn, label, fn) {
  const old = btn.innerHTML;
  btn.disabled = true;
  btn.innerHTML = `<span class="spinner"></span>${esc(label)}`;
  try { return await fn(); } finally { btn.disabled = false; btn.innerHTML = old; }
}

function setStep(id, state) {
  const el = $(id);
  el.classList.toggle('locked', state === 'locked');
  el.classList.toggle('done', state === 'done');
}

function evalLine(e) {
  if (!e) return '—';
  return num(e.auc) ? `AUC ${fix(e.auc)} · recall ${pct(e.recall)} · FPR ${pct(e.fpr)}` : `FPR ${pct(e.fpr)} (no labelled anomalies)`;
}

/* ---------- 1. Connect ---------- */
function showConnected(info, server) {
  INFO = info;
  $('#cohortName').textContent = PRETTY[info.cohort] || info.cohort;
  $('#kRound').textContent = info.round;
  $('#dataSub').textContent = info.channels
    ? `Raw CSV, one row per sample · ${info.channels.length} channels · ${info.window}-row windows`
    : `CSV with the cohort's ${info.n_features} pre-computed features`;
  msg('#connectMsg', `Connected to cohort ${info.cohort} · ${info.n_features} features per window.`);
  setStep('#cardConnect', 'done');
  if (!STATE?.report) setStep('#cardData', 'open');
  if (server) {
    const a = $('#coordLink');
    a.href = server;
    a.hidden = false;
    $('#srv').value = server;
  }
}

$('#connectForm').addEventListener('submit', (ev) => {
  ev.preventDefault();
  if ($('#connectBtn').disabled) return;
  connect();
});

const connect = () => busy($('#connectBtn'), 'Connecting…', async () => {
  try {
    const server = $('#srv').value.trim();
    if (!server || !$('#key').value.trim()) throw new Error('Enter the coordinator URL and your API key');
    const info = await api('/api/connect', { server, key: $('#key').value.trim() });
    showConnected(info, server);
    await refresh();
    pollFederation();
    toast(`Connected to ${PRETTY[info.cohort] || info.cohort}`);
  } catch (e) {
    msg('#connectMsg', e.message, true);
  }
});

/* ---------- 2. Load + map data ---------- */
function options(cols, selected) {
  return ['', ...cols].map((c) => `<option value="${esc(c)}"${c === selected ? ' selected' : ''}>${c ? esc(c) : '—'}</option>`).join('');
}

function renderMapping() {
  const cols = UP.columns;
  const guessLabel = cols.find((c) => /anom|label/i.test(c)) || '';
  const guessTime = cols.find((c) => /time|date/i.test(c)) || '';
  let h = '';
  if (UP.mode === 'timeseries') {
    h += '<p class="hint" style="margin-top:14px">Map each platform channel to one of your columns. Suggestions are guesses: check them.</p><table class="map-table">';
    for (const ch of INFO.channels) {
      h += `<tr><td><span class="mono">${esc(ch)}</span></td><td><label class="field"><select data-ch="${esc(ch)}">${options(cols, UP.suggested_mapping?.[ch] || '')}</select></label></td></tr>`;
    }
    h += '</table><div class="controls" style="margin-top:12px">' +
      `<label class="field">Time column<small>optional</small><select id="timeCol">${options(cols, guessTime)}</select></label>` +
      `<label class="field">Window size<small>rows per window</small><input id="win" type="number" value="${INFO.window}" min="10" max="1000" /></label></div>`;
  } else {
    h += '<p class="hint" style="margin-top:14px">This cohort takes pre-computed feature vectors (matched by name, else by position).</p>';
  }
  h += `<label class="field" style="margin-top:12px">Anomaly label column<small>optional · 0 = normal, 1 = anomaly · used only for local evaluation</small><select id="labelCol">${options(cols, guessLabel)}</select></label>`;
  h += '<div class="btn-row"><button class="btn btn-dark" id="prepareBtn">Prepare data</button></div>';
  $('#mapping').innerHTML = h;
  $('#prepareBtn').addEventListener('click', prepare);
}

$('#file').addEventListener('change', async () => {
  const input = $('#file');
  const f = input.files[0];
  if (!f) return;
  $('#fileLabel').textContent = 'Reading…';
  try {
    UP = await api('/api/upload?filename=' + encodeURIComponent(f.name), undefined, f);
    $('#fileLabel').textContent = f.name;
    msg('#dataMsg', `${UP.rows.toLocaleString()} rows · ${UP.columns.length} columns read locally.`);
    $('#dataSummary').innerHTML = '';
    setStep('#cardData', 'open');
    setStep('#cardTrain', 'locked');
    renderMapping();
  } catch (e) {
    $('#fileLabel').textContent = 'Choose CSV file';
    msg('#dataMsg', e.message, true);
  } finally {
    input.value = '';
  }
});

function renderReport(r, filename) {
  const normal = r.benign_windows || 0;
  const anomalous = r.anomalous_windows || 0;
  $('#dataSummary').innerHTML =
    `<div style="margin-top:14px">${splitBar(normal, anomalous)}</div>` +
    `<div class="dist-meta"><span><i class="lg-benign"></i>Normal <b>${normal}</b></span>` +
    `<span><i class="lg-attack"></i>Anomalous <b>${r.anomalous_windows ?? '—'}</b> <em>${r.labelled ? 'local eval only' : 'no labels'}</em></span></div>` +
    '<dl class="kv rows">' +
    (filename ? `<div><dt>File</dt><dd class="mono">${esc(filename)}</dd></div>` : '') +
    `<div><dt>Rows</dt><dd>${(r.rows ?? 0).toLocaleString()}</dd></div>` +
    `<div><dt>Windows used</dt><dd>${r.windows_used}${num(r.windows_dropped_missing) && r.windows_dropped_missing ? ` <span class="muted">(${r.windows_dropped_missing} dropped: missing values)</span>` : ''}</dd></div>` +
    `<div><dt>Training windows (normal, 70%)</dt><dd>${r.train_windows}</dd></div>` +
    `<div><dt>Features per window</dt><dd>${r.features}</dd></div></dl>`;
}

async function prepare() {
  const mapping = {};
  document.querySelectorAll('#mapping select[data-ch]').forEach((s) => { mapping[s.dataset.ch] = s.value || null; });
  const body = {
    mapping,
    mode: UP.mode,
    label_col: $('#labelCol').value || null,
    time_col: UP.mode === 'timeseries' ? ($('#timeCol').value || null) : null,
    window: UP.mode === 'timeseries' ? Number($('#win').value) : INFO.window,
  };
  await busy($('#prepareBtn'), 'Preparing…', async () => {
    try {
      const r = await api('/api/prepare', body);
      msg('#dataMsg', 'Data ready. Windows were summarised locally into the cohort features.');
      renderReport(r, UP.filename);
      setStep('#cardData', 'done');
      setStep('#cardTrain', 'open');
      toast(`${r.windows_used} windows ready`);
    } catch (e) {
      msg('#dataMsg', e.message, true);
    }
  });
}

/* ---------- 3. Rounds ---------- */
function roundSettings() {
  const clipRaw = $('#clip').value.trim();
  const clip = clipRaw ? Number(clipRaw) : null;
  const noise = Number($('#noise').value || 0);
  if (clipRaw && !(clip > 0)) throw new Error('Clip norm must be a positive number, or empty for off');
  if (noise > 0 && !clip) throw new Error('Noise needs a clip norm (noise is scaled by it)');
  return { epochs: Number($('#ep').value), lr: Number($('#lr').value), dp_clip: clip, dp_noise: noise };
}

$('#roundBtn').addEventListener('click', () => busy($('#roundBtn'), 'Training…', async () => {
  try {
    const r = await api('/api/round', roundSettings());
    msg('#trainMsg', r.server.aggregated
      ? `Round ${r.round} complete: the federation aggregated, now at round ${r.server.new_round}.`
      : `Update for round ${r.round} sent. Waiting for the other companies in your cohort.`);
    toast(r.server.aggregated ? `Round ${r.round} aggregated` : 'Update sent');
    await refresh();
    pollFederation();
  } catch (e) {
    msg('#trainMsg', e.message, true);
  }
}));

$('#evalBtn').addEventListener('click', () => busy($('#evalBtn'), 'Scoring…', async () => {
  try {
    await api('/api/evaluate', {});
    await refresh();
  } catch (e) {
    msg('#trainMsg', e.message, true);
  }
}));

/* ---------- Rendering ---------- */
function latestEval() {
  // Newest of: an explicit evaluation, or the pre-training evaluation recorded with a round.
  const fromEvals = (STATE.evals || []).map((e) => ({ round: e.round, eval: e.eval, kind: 'Evaluation', t: e.time }));
  const fromLog = (STATE.log || []).map((r) => ({ round: r.round, eval: r.global_model_eval, kind: 'Before local training' }));
  const all = [...fromLog, ...fromEvals];
  if (!all.length) return null;
  return all.reduce((best, x) => (x.round > best.round || (x.round === best.round && x.kind === 'Evaluation') ? x : best));
}

function renderEval() {
  const le = latestEval();
  if (!le) return;
  const e = le.eval;
  $('#kAuc').textContent = num(e.auc) ? fix(e.auc) : '—';
  $('#kFpr').textContent = pct(e.fpr);
  $('#evalSub').textContent = `Global model round ${le.round} · ${le.kind}`;
  $('#evalBody').innerHTML =
    (num(e.auc) ? `<div class="big">${fix(e.auc)}</div><div class="big-label">ROC-AUC on your held-out windows</div>` +
      statBar('Recall (anomalies caught)', e.recall) +
      statBar('PR-AUC', e.pr_auc)
      : '<div class="empty-card" style="margin-bottom:8px">No labelled anomalies: only the false-alarm rate can be measured.</div>') +
    statBar('False-alarm rate', e.fpr, 'orange') +
    `<div class="threshold-note">Local threshold <b>${fix(e.threshold, 4)}</b><span class="muted">· 99th percentile of your own normal validation error, never sent to the coordinator</span></div>`;
}

function drawCharts() {
  if (!STATE) return;
  const log = STATE.log || [];
  const labels = log.map((r) => `R${r.round}`);
  drawLineChart($('#qualityChart'), [
    { name: 'ROC-AUC', color: COLORS.green, values: log.map((r) => (num(r.global_model_eval?.auc) ? r.global_model_eval.auc * 100 : null)), format: (v) => v.toFixed(1) + '%' },
    { name: 'Recall', color: BLUE, values: log.map((r) => (num(r.global_model_eval?.recall) ? r.global_model_eval.recall * 100 : null)), format: (v) => v.toFixed(1) + '%' },
    { name: 'False-alarm rate', color: COLORS.orange, values: log.map((r) => (num(r.global_model_eval?.fpr) ? r.global_model_eval.fpr * 100 : null)), format: (v) => v.toFixed(1) + '%' },
  ], labels);
  drawLineChart($('#trainChart'), [
    { name: 'Training loss', color: COLORS.green, values: log.map((r) => (num(r.train_loss) ? r.train_loss : null)) },
    { name: 'Update norm', color: COLORS.orange, values: log.map((r) => (num(r.update_norm) ? r.update_norm : null)) },
  ], labels);
}

function renderLog() {
  const log = STATE.log || [];
  // A round is aggregated once the cohort has moved past it, which usually happens when ANOTHER company
  // submits last, so the server's reply to our own upload is not enough.
  const current = Math.max(FED_ROUND ?? -1, STATE.info?.round ?? -1);
  $('#kRounds').textContent = log.length;
  $('#log').innerHTML = log.slice().reverse().map((r) => `<article class="history-row">
      <div class="history-id"><span class="mono">Round ${r.round}</span><small>${r.server?.clipped ? 'update clipped by server' : 'update accepted'}</small></div>
      <div class="history-body">
        <div class="history-meta">${esc(evalLine(r.global_model_eval))}</div>
        <div class="history-prov"><span>Training loss ${fix(r.train_loss, 4)} · update norm ${fix(r.update_norm, 3)}</span></div>
      </div>
      ${r.server?.aggregated || r.round < current
        ? `<span class="badge live">Aggregated → R${r.round + 1}</span>`
        : '<span class="badge warn">Sent · waiting for others</span>'}
    </article>`).join('') || '<div class="empty-card">No rounds yet.</div>';
}

async function refresh() {
  STATE = await api('/api/state');
  if (STATE.info) {
    showConnected(STATE.info, STATE.server);
    if (STATE.report) {
      renderReport(STATE.report, STATE.filename);
      msg('#dataMsg', 'Data ready. Windows were summarised locally into the cohort features.');
      setStep('#cardData', 'done');
      setStep('#cardTrain', 'open');
    }
  }
  renderLog();
  renderEval();
  drawCharts();
  renderTopology();
}

/* v1-style animated link: this node -> coordinator -> global model back to this node. */
let topoSig = '';
function renderTopology() {
  const root = $('#flow');
  if (!INFO) return;
  const log = STATE?.log || [];
  const last = log[log.length - 1];
  const le = STATE ? latestEval() : null;
  const round = FED?.round ?? INFO.round;
  const sent = !!FED?.submitted_this_round;
  const offline = !!FED?.error;
  const sig = JSON.stringify([INFO.cohort, round, sent, offline, log.length, le?.round, le?.kind, STATE?.report?.train_windows]);
  if (sig === topoSig && root._edges) return; // unchanged: keep the running animation instead of replaying it
  topoSig = sig;
  const r = STATE?.report;
  const e = le?.eval;
  $('#topoSub').textContent = offline ? 'Coordinator unreachable'
    : sent ? `Your update for round ${round} is in · waiting for the rest of the cohort`
      : `Round ${round} · ${r ? 'ready to train and upload' : 'prepare your data to join'}`;
  root.innerHTML = `
    <svg class="flow-lines" aria-hidden="true"></svg>
    <div class="flow-labels"></div>
    <div class="fd-col"><div class="fd-col-title">This company</div><div class="fd-stack">
      <article class="fd-node" data-node="me">
        <div class="fd-head"><span class="fd-icon">${ICONS.node}</span><strong>Local node</strong>
          <span class="tag ${sent ? 'ok' : r ? 'warn' : ''}">${sent ? 'Sent' : r ? 'Ready' : 'No data'}</span></div>
        <div class="fd-chips">
          <span>${r ? `${r.train_windows} training windows` : 'No data prepared'}</span>
          ${last ? `<span>Loss ${fix(last.train_loss, 3)}</span><span>‖Δ‖ ${fix(last.update_norm, 2)}</span>` : ''}
        </div>
      </article></div></div>
    <div class="fd-col fd-mid"><div class="fd-col-title">Coordinator</div><div class="fd-stack">
      <article class="fd-node fd-server" data-node="server">
        <div class="fd-head"><span class="fd-icon dark">${ICONS.server}</span>
          <div><strong>${esc(PRETTY[INFO.cohort] || INFO.cohort)}</strong><small>Global round ${round}</small></div></div>
        <dl class="fd-kv">
          <div><dt>Joined</dt><dd>${log.length} rounds</dd></div>
          <div><dt>Features</dt><dd>${INFO.n_features}</dd></div>
        </dl>
        <p class="fd-foot">Receives only the weight delta and a row count</p>
      </article></div></div>
    <div class="fd-col"><div class="fd-col-title">Global model on your data</div><div class="fd-stack">
      <article class="fd-node" data-node="model">
        <div class="fd-head"><span class="fd-icon">${ICONS.model}</span><strong>Global R${le ? le.round : round}</strong>
          <span class="tag ${e ? 'ok' : ''}">${e ? 'Scored' : 'Not scored'}</span></div>
        <div class="fd-chips">${e
          ? `${num(e.auc) ? `<span>AUC ${fix(e.auc)}</span>` : ''}<span>FPR ${pct(e.fpr)}</span><span>Local threshold</span>`
          : '<span>Run a round or evaluate</span>'}</div>
      </article></div></div>`;
  root._edges = offline ? [] : [
    { from: 'me', to: 'server', tone: sent ? 'accent' : 'muted', label: 'Update' },
    { from: 'server', to: 'model', tone: sent ? 'muted' : 'accent', label: sent ? 'Pending' : 'Global' },
  ];
  requestAnimationFrame(() => drawConnectors(root, root._edges));
}

/* Live cohort position: are we waiting for other companies, or is a new global model ready? */
let pollTimer = null;
async function pollFederation() {
  clearTimeout(pollTimer);
  if (!INFO) return;
  const badge = $('#fedBadge');
  try {
    const f = await api('/api/federation');
    FED = f;
    $('#kRound').textContent = f.round;
    if (f.round !== FED_ROUND) {
      FED_ROUND = f.round;
      if (STATE) renderLog();
    }
    if (f.submitted_this_round) {
      badge.className = 'badge warn';
      badge.textContent = `Round ${f.round} · waiting for other companies`;
    } else {
      badge.className = 'badge live';
      badge.textContent = `Round ${f.round} · ready to train`;
    }
  } catch (e) {
    FED = { error: true };
    badge.className = 'badge idle';
    badge.textContent = 'Coordinator unreachable';
  }
  renderTopology();
  pollTimer = setTimeout(pollFederation, 4000);
}

let resizeTimer;
function redrawConnectors() { const root = $('#flow'); if (root && root._edges) drawConnectors(root, root._edges); }
window.addEventListener('resize', () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(() => { drawCharts(); redrawConnectors(); }, 150); });
if (document.fonts) document.fonts.ready.then(redrawConnectors); // node sizes change once the web fonts load

refresh().then(pollFederation).catch((e) => toast(e.message, 'error'));
