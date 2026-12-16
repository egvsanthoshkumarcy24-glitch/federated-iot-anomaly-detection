/* Coordinator dashboard: cohorts, members, round history and training charts. Polls /public/status. */
const $ = (s, root = document) => root.querySelector(s);
const { esc, num, pct, fix, drawLineChart, drawConnectors, COLORS, ICONS } = window.UI;
const PALETTE = [COLORS.green, COLORS.orange, '#3d7ea6', '#8a5cc2', '#c49a00', '#2f8f83'];
const PRETTY = { cold_chain: 'Cold chain', manufacturing: 'Manufacturing', universal: 'Universal (mixed domains)', iot_nbaiot: 'IoT · N-BaIoT' };

let lastJson = '';
let lastData = null;
const sections = new Map(); // cohort name -> section element (kept so charts are not rebuilt on every poll)

function setLive(ok, text) {
  const el = $('#liveStatus');
  el.className = 'status' + (ok ? ' online' : '');
  el.lastElementChild.textContent = text;
}

function cohortSection(name) {
  if (sections.has(name)) return sections.get(name);
  const el = document.createElement('section');
  el.className = 'card cohort';
  el.innerHTML = `
    <div class="card-head wrap">
      <div><div class="eyebrow">Cohort</div><h3 style="font-size:20px;margin-top:2px">${esc(PRETTY[name] || name)}</h3>
        <p class="sub" data-k="sub"></p></div>
      <div class="cohort-badges" data-k="badges"></div>
    </div>
    <div class="members" data-k="members"></div>
    <div class="sub-card topo">
      <div class="card-head" style="margin-bottom:12px">
        <div><h3 style="font-size:14px">FedAvg topology</h3><p class="sub" data-k="topoSub"></p></div>
        <div class="segmented" data-k="topoRounds"></div>
      </div>
      <div class="flow-diagram" data-k="flow"></div>
    </div>
    <div class="chart-grid">
      <div class="sub-card">
        <div class="card-head" style="margin-bottom:8px"><div><h3 style="font-size:14px">Training loss by company</h3>
          <p class="sub">Mean local reconstruction loss reported with each update</p></div></div>
        <div class="legend" data-k="lossLegend" style="margin-bottom:6px"></div>
        <canvas data-k="lossChart" height="220"></canvas>
      </div>
      <div class="sub-card">
        <div class="card-head" style="margin-bottom:8px"><div><h3 style="font-size:14px">Update size per round</h3>
          <p class="sub" data-k="normSub">L2 norm of weight changes</p></div></div>
        <div class="legend" style="margin-bottom:6px"><span><i class="lg-benign"></i>Mean company update</span><span><i class="lg-attack"></i>Global model step</span></div>
        <canvas data-k="normChart" height="220"></canvas>
      </div>
    </div>
    <div class="card-head" style="margin:6px 0 4px"><div><h3 style="font-size:14px">Round history</h3><p class="sub">Most recent first · FedAvg weight = share of the cohort's (capped) sample count</p></div></div>
    <div data-k="history"></div>`;
  $('#cohorts').appendChild(el);
  sections.set(name, el);
  return el;
}

function drawCohortCharts(el, c) {
  const hist = c.history || [];
  const labels = hist.map((r) => `R${r.round}`);
  const companies = [...new Set(hist.flatMap((r) => r.clients.map((x) => x.company)))];
  drawLineChart(
    $('[data-k="lossChart"]', el),
    companies.map((name, i) => ({
      name,
      color: PALETTE[i % PALETTE.length],
      values: hist.map((r) => { const x = r.clients.find((y) => y.company === name); return x && num(x.train_loss) ? x.train_loss : null; }),
    })),
    labels,
  );
  $('[data-k="lossLegend"]', el).innerHTML = companies.map((n, i) => `<span><i class="lg-c${i % PALETTE.length}"></i>${esc(n)}</span>`).join('');
  drawLineChart(
    $('[data-k="normChart"]', el),
    [
      { name: 'Mean company update', color: COLORS.green, values: hist.map((r) => {
        const v = r.clients.map((x) => x.update_norm).filter(num);
        return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null;
      }) },
      { name: 'Global model step', color: COLORS.orange, values: hist.map((r) => (num(r.global_step_norm) ? r.global_step_norm : null)) },
    ],
    labels,
  );
}

/* v1-style animated topology: companies -> coordinator -> companies, for the live round or a past one. */
function renderTopology(el, c) {
  const hist = c.history || [];
  if (el._view !== 'live' && !(Number.isInteger(el._view) && el._view < hist.length)) el._view = 'live';
  const view = el._view;
  const seg = $('[data-k="topoRounds"]', el);
  seg.innerHTML = hist.slice(-6).map((r) => { const i = hist.indexOf(r);
    return `<button class="${view === i ? 'active' : ''}" data-view="${i}">R${r.round}</button>`; }).join('') +
    `<button class="${view === 'live' ? 'active' : ''}" data-view="live">Live</button>`;
  seg.querySelectorAll('button').forEach((b) => b.addEventListener('click', () => {
    el._view = b.dataset.view === 'live' ? 'live' : +b.dataset.view;
    renderTopology(el, el._cohort);
  }));

  const root = $('[data-k="flow"]', el);
  const node = (id, icon, title, tag, tagCls, chips) => `
    <article class="fd-node" data-node="${id}">
      <div class="fd-head"><span class="fd-icon">${icon}</span><strong title="${esc(title)}">${esc(title)}</strong>
        <span class="tag ${tagCls}">${esc(tag)}</span></div>
      <div class="fd-chips">${chips.map((x) => `<span>${esc(x)}</span>`).join('')}</div>
    </article>`;
  let left, right, center, edges, sub;
  if (view === 'live') {
    const sent = new Set(c.submitted || []);
    const members = c.members || [];
    sub = `Round ${c.round} in progress · ${sent.size}/${c.min_clients} updates needed to aggregate`;
    left = members.map((m, i) => node(`src-${i}`, ICONS.node, m, sent.has(m) ? 'Sent' : 'Training', sent.has(m) ? 'ok' : 'warn',
      [sent.has(m) ? 'Δ update uploaded' : 'Not submitted yet', `Model R${c.round}`])).join('');
    right = members.map((m, i) => node(`dst-${i}`, ICONS.model, m, `R${c.round}`, 'ok',
      [`Holds global R${c.round}`, `R${c.round + 1} after aggregation`])).join('');
    center = `
      <article class="fd-node fd-server" data-node="server">
        <div class="fd-head"><span class="fd-icon dark">${ICONS.server}</span>
          <div><strong>Coordinator</strong><small>Collecting round ${c.round}</small></div></div>
        <dl class="fd-kv">
          <div><dt>Updates in</dt><dd>${sent.size} / ${c.min_clients}</dd></div>
          <div><dt>Waiting for</dt><dd>${c.waiting_for}</dd></div>
          <div><dt>Clip limit</dt><dd>${fix(c.max_update_norm, 1)}</dd></div>
          <div><dt>Features</dt><dd>${c.features}</dd></div>
        </dl>
        <p class="fd-foot">Aggregates automatically at ${c.min_clients} updates</p>
      </article>`;
    edges = [
      ...members.map((m, i) => ({ from: `src-${i}`, to: 'server', tone: sent.has(m) ? 'accent' : 'muted', label: i === Math.floor(members.length / 2) ? 'Δ update' : '' })),
      ...members.map((m, i) => ({ from: 'server', to: `dst-${i}`, tone: 'accent', label: i === Math.floor(members.length / 2) ? `Global R${c.round}` : '' })),
    ];
  } else {
    const r = hist[view];
    const cl = r.clients || [];
    sub = `Round ${r.round} · aggregated ${r.time}`;
    left = cl.map((x, i) => node(`src-${i}`, ICONS.node, x.company, x.clipped ? 'Clipped' : 'Update', x.clipped ? 'warn' : 'ok',
      [`${x.n_samples} rows`, `‖Δ‖ ${fix(x.update_norm, 2)}`, `Loss ${fix(x.train_loss, 3)}`])).join('');
    right = cl.map((x, i) => node(`dst-${i}`, ICONS.model, x.company, 'Received', 'ok',
      [`Global R${r.round}`, `Weight ${pct(x.weight, 0)}`])).join('');
    center = `
      <article class="fd-node fd-server" data-node="server">
        <div class="fd-head"><span class="fd-icon dark">${ICONS.server}</span>
          <div><strong>FedAvg</strong><small>Round ${r.round}</small></div></div>
        <dl class="fd-kv">
          <div><dt>Global step</dt><dd>${fix(r.global_step_norm, 3)}</dd></div>
          <div><dt>Clients</dt><dd>${cl.length}</dd></div>
          <div><dt>Clipped</dt><dd>${cl.filter((x) => x.clipped).length}</dd></div>
          <div><dt>Rows</dt><dd>${cl.reduce((a, x) => a + (x.n_samples || 0), 0).toLocaleString()}</dd></div>
        </dl>
        <p class="fd-foot">Weighted by sample count (capped per company)</p>
      </article>`;
    edges = [
      ...cl.map((x, i) => ({ from: `src-${i}`, to: 'server', tone: 'accent', label: i === Math.floor(cl.length / 2) ? 'Δ update' : '' })),
      ...cl.map((x, i) => ({ from: 'server', to: `dst-${i}`, tone: 'accent', label: i === Math.floor(cl.length / 2) ? 'Global model' : '' })),
    ];
  }
  $('[data-k="topoSub"]', el).textContent = sub;
  if (!left) { root.innerHTML = '<div class="empty-card">No companies registered in this cohort yet.</div>'; root._edges = null; return; }
  root.innerHTML = `
    <svg class="flow-lines" aria-hidden="true"></svg>
    <div class="flow-labels"></div>
    <div class="fd-col"><div class="fd-col-title">Local training</div><div class="fd-stack">${left}</div></div>
    <div class="fd-col fd-mid"><div class="fd-col-title">Weighted average</div><div class="fd-stack">${center}</div></div>
    <div class="fd-col"><div class="fd-col-title">${view === 'live' ? 'Current global model' : 'Redistribution'}</div><div class="fd-stack">${right}</div></div>`;
  root._edges = edges;
  requestAnimationFrame(() => drawConnectors(root, edges));
}

function redrawConnectors() {
  sections.forEach((el) => { const root = $('[data-k="flow"]', el); if (root && root._edges) drawConnectors(root, root._edges); });
}

function renderCohort(name, c) {
  const el = cohortSection(name);
  const sent = new Set(c.submitted || []);
  $('[data-k="sub"]', el).textContent =
    `${c.features} features per window · aggregates when ${c.min_clients} compan${c.min_clients === 1 ? 'y has' : 'ies have'} submitted`;
  $('[data-k="badges"]', el).innerHTML =
    `<span class="badge live">Round ${c.round}</span>` +
    (c.waiting_for > 0
      ? `<span class="badge warn">Waiting for ${c.waiting_for} more update${c.waiting_for === 1 ? '' : 's'}</span>`
      : '<span class="badge idle">Aggregating…</span>');
  $('[data-k="members"]', el).innerHTML = (c.members || []).map((m) =>
    `<span class="member ${sent.has(m) ? 'sent' : ''}"><i class="node-dot ${sent.has(m) ? 'on' : ''}"></i>${esc(m)}<small>${sent.has(m) ? 'update sent' : 'not yet'}</small></span>`,
  ).join('') || '<span class="muted">No members yet</span>';
  $('[data-k="normSub"]', el).textContent = `L2 norm of weight changes · updates above ${fix(c.max_update_norm, 1)} are clipped`;
  $('[data-k="history"]', el).innerHTML = (c.history || []).slice().reverse().map((r) => {
    const clipped = r.clients.some((x) => x.clipped);
    return `<article class="history-row">
      <div class="history-id"><span class="mono">Round ${r.round}</span><small>${esc(r.time)}</small></div>
      <div class="history-body">
        <div class="history-meta">${r.clients.length} updates · global step ${fix(r.global_step_norm, 4)}</div>
        <div class="round-clients">${r.clients.map((x) =>
          `<span class="chip ${x.clipped ? 'clipped' : ''}" title="update norm ${fix(x.update_norm, 3)} · loss ${fix(x.train_loss, 3)}">` +
          `<b>${esc(x.company)}</b>${x.n_samples} rows · ${pct(x.weight, 0)} · ‖Δ‖ ${fix(x.update_norm, 2)}${x.clipped ? ' · clipped' : ''}</span>`).join('')}</div>
      </div>
      <span class="badge ${clipped ? 'warn' : 'live'}">${clipped ? 'Clipped update' : 'Aggregated'}</span>
    </article>`;
  }).join('') || '<div class="empty-card">No round aggregated yet. Companies press “Run one round” on their local node.</div>';
  el._cohort = c;
  renderTopology(el, c);
  drawCohortCharts(el, c);
}

function render(d) {
  const cohorts = Object.entries(d.cohorts || {});
  $('#kCohorts').textContent = cohorts.length;
  $('#kCompanies').textContent = d.companies ?? '—';
  $('#kRounds').textContent = cohorts.reduce((a, [, c]) => a + c.round, 0);
  $('#kUpdates').textContent = cohorts.reduce((a, [, c]) => a + (c.submitted || []).length, 0);
  if (!cohorts.length) return;
  const empty = $('#cohorts > .empty-card');
  if (empty) empty.remove();
  cohorts.forEach(([name, c]) => renderCohort(name, c));
}

function toast(text, type = 'info') {
  const el = $('#toast');
  el.textContent = text;
  el.className = `toast show ${type === 'error' ? 'error' : ''}`;
  clearTimeout(toast.t);
  toast.t = setTimeout(() => { el.className = 'toast'; }, 3200);
}

async function refresh() {
  try {
    const r = await fetch('/public/status');
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || r.statusText);
    setLive(true, 'Live');
    const json = JSON.stringify(d);
    if (json === lastJson) return;
    const before = lastData;
    lastJson = json;
    lastData = d;
    render(d);
    if (before) {
      for (const [n, c] of Object.entries(d.cohorts)) {
        const prev = before.cohorts[n];
        if (prev && c.round > prev.round) toast(`${PRETTY[n] || n}: round ${c.round} aggregated`);
      }
    }
  } catch (e) {
    setLive(false, 'Offline');
  }
}

let resizeTimer;
window.addEventListener('resize', () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => {
    if (lastData) Object.entries(lastData.cohorts).forEach(([n, c]) => drawCohortCharts(sections.get(n), c));
    redrawConnectors();
  }, 150);
});
if (document.fonts) document.fonts.ready.then(redrawConnectors); // node sizes change once the web fonts load

refresh();
setInterval(refresh, 3000);
