const company=(location.pathname.split('/').filter(Boolean).pop()||'A').toUpperCase();
const $=(s)=>document.querySelector(s);
document.title=`Company ${company} Local Node`;
$('#companyName').textContent=`Company ${company}`;

$('#companyFile').addEventListener('change',async()=>{
  const file=$('#companyFile').files[0]; if(!file)return;
  const form=new FormData();form.append('file',file);
  try{
    const response=await fetch(`/api/upload/${company}?sample_cap=3000`,{method:'POST',body:form});
    const result=await response.json();if(!response.ok)throw new Error(result.detail||'Upload failed');
    refresh();
  }catch(error){$('#companyMeta').textContent=error.message}
});

function drawCompanyLine(canvasId, series, labels){
  const canvas=document.getElementById(canvasId); if(!canvas)return;
  const ctx=canvas.getContext('2d'); const w=canvas.width=canvas.offsetWidth||700; const h=canvas.height;
  ctx.clearRect(0,0,w,h); ctx.font='11px sans-serif'; ctx.strokeStyle='#d8ddd7'; ctx.fillStyle='#68766f';
  ctx.beginPath();ctx.moveTo(42,12);ctx.lineTo(42,h-28);ctx.lineTo(w-12,h-28);ctx.stroke();
  const flat=series.flat(); const max=Math.max(...flat,1); const min=Math.min(...flat,0);
  series.forEach((values,index)=>{ctx.strokeStyle=index?'#ed7a3b':'#176b57';ctx.beginPath();values.forEach((value,i)=>{const x=42+i*((w-54)/Math.max(1,values.length-1));const y=h-28-(value-min)/(max-min)*(h-42);i?ctx.lineTo(x,y):ctx.moveTo(x,y)});ctx.stroke()});
  labels.forEach((label,i)=>{const x=42+i*((w-54)/Math.max(1,labels.length-1));ctx.fillStyle='#68766f';ctx.fillText(String(label),x-2,h-10)});
}

async function refresh(){
  try{
    const response=await fetch(`/api/company/${company}/status`);
    const data=await response.json();
    const status=$('#companyStatus');
    if(data.data.uploaded){
      status.textContent='DATA READY';status.className='badge live';
      $('#companyMeta').textContent=`${data.data.filename} · ${data.data.sampled_rows}/${data.data.source_rows} rows · ${data.data.features} features · SHA256 ${data.data.source_sha256.slice(0,12)}…`;
      const total=data.data.rows||1;
      const benign=data.data.benign||0;const attack=data.data.attack||0;
      $('#distribution').innerHTML=`<div class="dist-meta"><span>Benign ${benign}</span><span>Attack ${attack}</span></div><div class="round-bar"><i style="width:${(benign/total)*100}%"></i></div><div class="round-bar"><i style="width:${(attack/total)*100}%;background:var(--orange)"></i></div>`;
    }

    if(data.result){
      const m=data.result.metrics||{};
      $('#companyMetrics').innerHTML=`<div class="score">${((m.f1||0)*100).toFixed(1)}%</div><h3>Local test F1</h3><div class="small">Precision ${((m.precision||0)*100).toFixed(1)}% · Recall ${((m.recall||0)*100).toFixed(1)}%</div><div class="small">FPR ${((m.false_positive_rate||0)*100).toFixed(1)}% · FNR ${((m.false_negative_rate||0)*100).toFixed(1)}%</div><div class="small">Threshold ${data.result.threshold.toFixed(4)} · ${data.result.threshold_source}</div>`;
    }

    const roundsForChart=(data.rounds||[]).map(r=>r.local?.local_parameter_change_norm||0);
    const globalForChart=(data.rounds||[]).map(r=>r.server_global_change||0);
    drawCompanyLine('companyParameterChart',[roundsForChart,globalForChart],(data.rounds||[]).map(r=>`R${r.round}`));

    $('#companyRunHistory').innerHTML=(data.run_history||[]).map(run=>{
      const m=run.result?.metrics||{};
      const latestRound=run.rounds?.[run.rounds.length-1]?.local||{};
      return `<article class="round-card"><div class="round-head"><strong>${run.run_id}</strong><span>${run.timestamp}</span></div><div class="small">Seed ${run.seed} · F1 ${((m.f1||0)*100).toFixed(1)}% · FPR ${((m.false_positive_rate||0)*100).toFixed(1)}%</div><div class="small">Final local parameter update: ${(latestRound.local_parameter_change_norm||0).toFixed(4)}</div><div class="small">${latestRound.explanation||'No local explanation recorded.'}</div></article>`;
    }).join('') || '<div class="empty-card">No completed runs yet.</div>';

    if(data.rounds?.length){
      $('#roundJourney').innerHTML=data.rounds.map(r=>{
        const local=r.local||{};
        const layers=(local.largest_changed_layers||[]).slice(0,5).map(x=>`<div class="layer-row"><span>${x.parameter}</span><b>${x.change_norm.toFixed(4)}</b></div>`).join('');
        return `<article class="round-card wide-round"><div class="round-head"><strong>${r.run_id ? r.run_id+' · ' : ''}Round ${r.round}</strong><span>${r.redistributed?'Global model received':'Waiting for redistribution'}</span></div><div class="stage"><span class="done">Server base</span><span class="done">Local train</span><span class="done">Upload update</span><span class="done">FedAvg</span><span class="done">Received global</span></div><div class="dist-meta"><span>Training rows ${local.training_rows||'—'}</span><span>Update norm ${(local.local_parameter_change_norm||0).toFixed(4)}</span></div><div class="dist-meta"><span>Mean absolute change ${(local.mean_absolute_parameter_change||0).toFixed(6)}</span><span>Maximum absolute change ${(local.maximum_absolute_parameter_change||0).toFixed(6)}</span></div><div class="limitation"><b>Why parameters changed</b><p>${local.explanation||'The observed update is the difference between the base model and this Company local model. No causal traffic diagnosis is implied.'}</p></div><h3>Changed parameters</h3>${layers||'<div class="empty-card">No parameter changes reported</div>'}</article>`;
      }).join('');
    }

    const runF1=(data.run_history||[]).map(h=>((h.result?.metrics?.f1||0)*100));
    const runFpr=(data.run_history||[]).map(h=>((h.result?.metrics?.false_positive_rate||0)*100));
    drawCompanyLine('companyMetricChart',[runF1,runFpr],(data.run_history||[]).map(h=>h.run_id));
  }catch(error){$('#companyMeta').textContent=error.message}
}
refresh();setInterval(refresh,2000);
