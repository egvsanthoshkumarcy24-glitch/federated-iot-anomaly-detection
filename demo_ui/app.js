const $=(s)=>document.querySelector(s); const uploadRoot=$('#companyUploads');

for(const company of ['A','B','C']){
  uploadRoot.insertAdjacentHTML('beforeend',`<div class="upload-card" id="card-${company}"><div class="upload-head"><span>Company ${company}</span><span id="badge-${company}">EMPTY</span></div><input id="file-${company}" type="file" accept=".csv,text/csv"/><div class="upload-meta" id="meta-${company}">No file selected</div><a class="back" href="/company/${company}" target="_blank">Open Company ${company} page →</a></div>`);
}

async function refresh(){
  try{const r=await fetch('/api/status');const d=await r.json();$('#serverDot').parentElement.classList.add('online');$('#serverText').textContent='Server ready';renderStatus(d);renderHistory()}catch(e){$('#serverText').textContent='Server unavailable'}
}

function renderStatus(d){
  let count=0;
  for(const company of ['A','B','C']){
    const item=d.companies[company];const card=$(`#card-${company}`);
    if(item){count++;card.classList.add('ready');$(`#badge-${company}`).textContent='READY';$(`#meta-${company}`).textContent=`${item.filename} · ${item.sampled_rows}/${item.source_rows} rows · ${item.benign} benign · ${item.attack} attack · SHA256 ${item.source_sha256.slice(0,12)}…`}
    else{card.classList.remove('ready');$(`#badge-${company}`).textContent='EMPTY';$(`#meta-${company}`).textContent='No file selected'}
  }
  $('#trainBtn').disabled=count<2;
  renderDistribution(d.companies);
  renderCompanyDashboards(d.companies, d.active_run);
  if(d.active_run)renderRun(d.active_run);
  else renderNoActiveRun();
}

async function upload(company){
  const input=$(`#file-${company}`); if(!input.files[0])return;
  const cap=$('#sampleCap').value||3000; const fd=new FormData();fd.append('file',input.files[0]);
  try{const r=await fetch(`/api/upload/${company}?sample_cap=${cap}`,{method:'POST',body:fd});const d=await r.json();if(!r.ok)throw new Error(d.detail||'Upload failed');toast(`Company ${company} loaded`);refresh()}catch(e){toast(e.message)}
}

for(const company of ['A','B','C']){$(`#file-${company}`).addEventListener('change',()=>upload(company));}

function renderDistribution(companies){
  const entries=Object.entries(companies);if(!entries.length)return;
  $('#distributionGrid').innerHTML=entries.map(([company,item])=>{
    const total=item.rows||1;const benign=item.benign||0;const attack=item.attack||0;
    const b=Math.max(8,benign/total*70);const a=Math.max(8,attack/total*70);
    return `<article class="dist-card"><h3>Company ${company}</h3><div class="bars"><i class="bar" style="height:${b}px"></i><i class="bar attack" style="height:${a}px"></i></div><div class="dist-meta"><span>Benign ${benign}</span><span>Attack ${attack}</span></div></article>`
  }).join('')
}

function renderRun(run){
  $('#runTitle').textContent=`FedAvg run ${run.run_id}`;const badge=$('#runBadge');badge.textContent='RUN COMPLETE';badge.className='badge live';
  $('#metricsGrid').innerHTML=run.company_results.map(r=>{const m=r.metrics||{};return `<article class="metric-card"><div class="company">Company ${r.company}</div><div class="score">${((m.f1||0)*100).toFixed(1)}%</div><h3>F1 score</h3><div class="small">Precision ${(m.precision*100).toFixed(1)}% · Recall ${(m.recall*100).toFixed(1)}%</div><div class="small">FPR ${(m.false_positive_rate*100).toFixed(1)}% · FNR ${(m.false_negative_rate*100).toFixed(1)}%</div><div class="small">ROC-AUC ${(m.roc_auc||0).toFixed(3)} · PR-AUC ${(m.pr_auc||0).toFixed(3)}</div></article>`}).join('');
  $('#roundLog').innerHTML=run.round_logs.map(r=>{const clients=Object.entries(r.clients||{}).map(([company,c])=>`<article class="round-card"><div class="round-head"><strong>Company ${company} local update</strong><span>${c.training_rows} rows</span></div><div class="small">Local reconstruction error ${c.local_train_reconstruction_error.toFixed(4)}</div><div class="small">Parameter change norm ${c.local_parameter_change_norm.toFixed(3)}</div>${(c.largest_changed_layers||[]).slice(0,3).map(x=>`<div class="small">${x.parameter}: ${x.change_norm.toFixed(3)}</div>`).join('')}</article>`).join('');const largest=(r.server_aggregate?.largest_changed_layers||[]).slice(0,5).map(x=>`<div class="small">${x.parameter}: ${x.change_norm.toFixed(3)}</div>`).join('');return `<article class="round-card"><div class="round-head"><strong>Round ${r.round}</strong><span>${r.participating_clients} clients</span></div><div class="small">Server broadcast: ${r.broadcast_parameters?.parameter_count||0} parameter tensors · norm ${r.broadcast_parameters?.parameter_norm?.toFixed(3)||'—'}</div>${clients}<article class="round-card"><div class="round-head"><strong>FedAvg server aggregation</strong><span>${r.server_aggregate?.weighted_by||'weighted average'}</span></div><div class="small">Global parameter change: ${r.server_aggregate?.global_parameter_change_norm?.toFixed(3)||'—'}</div>${largest}<div class="small">Redistributed to: ${(r.redistribution?.global_model_sent_to||[]).join(', ')}</div></article></article>`}).join('');
  $('#anomalyGrid').innerHTML=run.company_results.map(r=>`<article class="round-card"><div class="round-head"><strong>Company ${r.company}</strong><span>${r.attack_test_rows||0} attacks</span></div><div class="anomaly-row"><span>Benign mean</span><div class="anomaly-track"><i style="width:${Math.min(100,(r.score_summary?.benign_mean||0)*5)}%"></i></div><b>${(r.score_summary?.benign_mean||0).toFixed(3)}</b></div><div class="anomaly-row"><span>Benign p95</span><div class="anomaly-track"><i style="width:${Math.min(100,(r.score_summary?.benign_p95||0)*5)}%"></i></div><b>${(r.score_summary?.benign_p95||0).toFixed(3)}</b></div><div class="anomaly-row"><span>Attack mean</span><div class="anomaly-track"><i style="width:${Math.min(100,(r.score_summary?.attack_mean||0)/100)}%"></i></div><b>${(r.score_summary?.attack_mean||0).toFixed(3)}</b></div><div class="small">Threshold ${r.threshold.toFixed(4)} · ${r.threshold_source}</div></article>`).join('');
  renderCompanyDashboards((Object.fromEntries(run.companies.map(company=>[company,{rows:run.company_results.find(r=>r.company===company)?.test_rows||0,benign:run.company_results.find(r=>r.company===company)?.benign_test_rows||0,attack:run.company_results.find(r=>r.company===company)?.attack_test_rows||0,filename:`Company ${company} local data`}]))),run);
}

$('#trainBtn').addEventListener('click',async()=>{
  $('#trainBtn').disabled=true;toast('Starting FedAvg rounds…');
  const body={seed:+$('#seed').value,rounds:+$('#rounds').value,local_epochs:+$('#localEpochs').value,hidden_dim:+$('#hidden').value,latent_dim:16,learning_rate:.001,epochs:+$('#rounds').value};
  try{const r=await fetch('/api/train',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});const d=await r.json();if(!r.ok)throw new Error(d.detail||'Training failed');renderRun(d);toast('Training complete');refresh()}catch(e){toast(e.message)}finally{$('#trainBtn').disabled=false}
});

$('#resetBtn').addEventListener('click',async()=>{await fetch('/api/reset',{method:'POST'});$('#runTitle').textContent='Waiting for company uploads';$('#runBadge').textContent='NOT TRAINED';$('#runBadge').className='badge idle';toast('Demo reset');refresh()});

document.querySelectorAll('.tab').forEach(tab=>tab.addEventListener('click',()=>{document.querySelectorAll('.tab').forEach(t=>t.classList.remove('active'));tab.classList.add('active');document.querySelectorAll('.tab-view').forEach(v=>v.classList.remove('active'));document.getElementById(tab.dataset.tab).classList.add('active');if(tab.dataset.tab==='history')renderHistory()}));
function toast(text){const el=$('#toast');el.textContent=text;el.classList.add('show');setTimeout(()=>el.classList.remove('show'),2800)}

function renderCompanyDashboards(companies, run){
  const entries=Object.entries(companies||{});
  if(!entries.length){
    $('#companyDashboards').innerHTML='<div class="empty-card">Upload a company to create a local dashboard.</div>';
    return;
  }
  const cards=entries.map(([company,item])=>{
    const result=(run?.company_results||[]).find(r=>r.company===company);
    const metrics=result?.metrics||{};
    const latestRound=run?.round_logs?.length ? run.round_logs[run.round_logs.length-1] : null;
    const client=latestRound?.clients?.[company];
    const largest=(client?.largest_changed_layers||[]).slice(0,3);
    let score='—'; let metricTitle='Waiting for FedAvg run'; let metricDetail='';
    if(result){
      score=((metrics.f1||0)*100).toFixed(1)+'%';
      metricTitle='Local test F1';
      metricDetail='<div class="small">FPR '+((metrics.false_positive_rate||0)*100).toFixed(1)+'% · FNR '+((metrics.false_negative_rate||0)*100).toFixed(1)+'%</div>';
    }
    let layerText='';
    largest.forEach(x=>{ layerText+='<div class="small">'+x.parameter+': '+x.change_norm.toFixed(3)+'</div>'; });
    const benignRatio=item.rows ? Math.min(100,(item.benign/item.rows)*100) : 0;
    return '<article class="metric-card"><div class="round-head"><div><div class="company">Company '+company+' local node</div><h3>'+item.filename+'</h3></div><b>'+item.rows+'</b></div>'+
      '<div class="dist-meta"><span>'+item.benign+' benign</span><span>'+item.attack+' attack</span></div>'+
      '<div class="round-bar"><i style="width:'+benignRatio+'%"></i></div><div class="score">'+score+'</div><h3>'+metricTitle+'</h3>'+metricDetail+
      '<div class="small">Local training rows: '+(client?.training_rows||'waiting')+'</div>'+
      '<div class="small">Local parameter update: '+(client?client.local_parameter_change_norm.toFixed(3):'waiting')+'</div>'+layerText+'</article>';
  });
  $('#companyDashboards').innerHTML=cards.join('');
}

function drawHistoryLine(canvasId, series, labels){
  const canvas=document.getElementById(canvasId); if(!canvas)return;
  const ctx=canvas.getContext('2d'); const w=canvas.width=canvas.offsetWidth||700; const h=canvas.height;
  ctx.clearRect(0,0,w,h);ctx.font='11px sans-serif';ctx.strokeStyle='#d8ddd7';ctx.fillStyle='#68766f';
  ctx.beginPath();ctx.moveTo(42,12);ctx.lineTo(42,h-28);ctx.lineTo(w-12,h-28);ctx.stroke();
  const flat=series.flat();const max=Math.max(...flat,1);const min=Math.min(...flat,0);
  series.forEach((values,index)=>{ctx.strokeStyle=index?'#ed7a3b':'#176b57';ctx.beginPath();values.forEach((value,i)=>{const x=42+i*((w-54)/Math.max(1,values.length-1));const y=h-28-(value-min)/(max-min)*(h-42);i?ctx.lineTo(x,y):ctx.moveTo(x,y)});ctx.stroke()});
  labels.forEach((label,i)=>{const x=42+i*((w-54)/Math.max(1,labels.length-1));ctx.fillText(String(label),x-2,h-10)});
}

async function renderHistory(){
  try{
    const response=await fetch('/api/history');const data=await response.json();const runs=data.runs||[];
    drawHistoryLine('historyParamChart',[runs.map(run=>run.round_logs.reduce((s,r)=>s+(r.server_aggregate?.global_parameter_change_norm||0),0))],runs.map(run=>run.run_id));
    drawHistoryLine('historyLossChart',runs.length?[runs[runs.length-1].round_logs.map(r=>r.mean_train_reconstruction_error)]:[[]],[0,1,2,3,4].map(n=>`R${n+1}`));
    $('#historyTable').innerHTML=runs.slice().reverse().map(run=>`<article class="round-card"><div class="round-head"><strong>${run.run_id}</strong><span>${run.timestamp}</span></div><div class="small">${run.schema_version===2?'Provenance verified':'Legacy run · source provenance unavailable'} · Seed ${run.seed} · ${run.companies.join(', ')} · ${run.rounds} rounds · ${run.local_epochs} local epoch(s)</div><div class="small">${run.schema_version===2?Object.entries(run.data_provenance||{}).map(([c,p])=>`${c}: ${p.filename} · SHA256 ${p.sha256.slice(0,12)}…`).join(' | '):'This archived record predates input hashes and cannot be linked conclusively to an uploaded CSV.'}</div></article>`).join('')||'<div class="empty-card">No completed runs yet.</div>';
  }catch(error){$('#historyTable').innerHTML=`<div class="empty-card">${error.message}</div>`}
}

refresh();

function renderNoActiveRun(){
  $('#runTitle').textContent='Waiting for uploads and a new training run';
  $('#runBadge').textContent='NO ACTIVE RUN';
  $('#runBadge').className='badge idle';
  $('#metricsGrid').innerHTML='<div class="empty-card">Archived runs are in Run history. Upload this session\'s company CSVs and start training to create a provenance-linked result.</div>';
  $('#roundLog').innerHTML='<div class="empty-card">No active FedAvg rounds.</div>';
  $('#anomalyGrid').innerHTML='<div class="empty-card">No active-run anomaly scores.</div>';
}
