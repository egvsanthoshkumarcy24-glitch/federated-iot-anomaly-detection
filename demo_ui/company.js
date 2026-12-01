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

async function refresh(){
  try{
    const response=await fetch(`/api/company/${company}/status`);
    const data=await response.json();
    const status=$('#companyStatus');
    if(data.data.uploaded){
      status.textContent='DATA READY';status.className='badge live';
      $('#companyMeta').textContent=`${data.data.filename} · ${data.data.rows} rows · ${data.data.features} features`;
      const total=data.data.rows||1;
      const benign=data.data.benign||0;const attack=data.data.attack||0;
      $('#distribution').innerHTML=`<div class="dist-meta"><span>Benign ${benign}</span><span>Attack ${attack}</span></div><div class="round-bar"><i style="width:${(benign/total)*100}%"></i></div><div class="round-bar"><i style="width:${(attack/total)*100}%;background:var(--orange)"></i></div>`;
    }

    if(data.result){
      const m=data.result.metrics||{};
      $('#companyMetrics').innerHTML=`<div class="score">${((m.f1||0)*100).toFixed(1)}%</div><h3>Local test F1</h3><div class="small">Precision ${((m.precision||0)*100).toFixed(1)}% · Recall ${((m.recall||0)*100).toFixed(1)}%</div><div class="small">FPR ${((m.false_positive_rate||0)*100).toFixed(1)}% · FNR ${((m.false_negative_rate||0)*100).toFixed(1)}%</div><div class="small">Threshold ${data.result.threshold.toFixed(4)} · ${data.result.threshold_source}</div>`;
    }

    if(data.rounds?.length){
      $('#roundJourney').innerHTML=data.rounds.map(r=>{
        const local=r.local||{};
        const layers=(local.largest_changed_layers||[]).slice(0,5).map(x=>`<div class="layer-row"><span>${x.parameter}</span><b>${x.change_norm.toFixed(4)}</b></div>`).join('');
        return `<article class="round-card wide-round"><div class="round-head"><strong>Round ${r.round}</strong><span>${r.redistributed?'Global model received':'Waiting for redistribution'}</span></div><div class="stage"><span class="done">Server base</span><span class="done">Local train</span><span class="done">Upload update</span><span class="done">FedAvg</span><span class="done">Received global</span></div><div class="dist-meta"><span>Training rows ${local.training_rows||'—'}</span><span>Update norm ${(local.local_parameter_change_norm||0).toFixed(4)}</span></div><h3>Changed parameters</h3>${layers||'<div class="empty-card">No parameter changes reported</div>'}</article>`;
      }).join('');
    }
  }catch(error){$('#companyMeta').textContent=error.message}
}
refresh();setInterval(refresh,2000);
