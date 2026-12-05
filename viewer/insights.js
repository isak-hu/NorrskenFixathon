/* Activity heatmap, event log with CSV export, and species helpers.
   Loaded after dashboard.js and shares its globals (map, feeds, DATA, openCamera ...). */
const Insights=(()=>{
  const cap=s=>s?s[0].toUpperCase()+s.slice(1):s;
  const plural=(n,label)=>n===1||/deer|sheep|moose$/.test(label)?label:label+'s';
  // Recorded wall-clock time of an observation, in the site's time zone.
  const recordedAt=(clip,t)=>new Date(Date.parse(clip.time)+t*1000);
  const clock=date=>date.toLocaleTimeString('sv-SE',{timeZone:'Europe/Stockholm'});
  const day=date=>date.toLocaleDateString('sv-SE',{timeZone:'Europe/Stockholm'});

  /* ---------- Activity heatmap: where animals usually are ---------- */
  // Sequential single hue (blue), dark -> light on the dark map: lighter means more activity.
  const HEAT_STEPS=['#1757ac','#257de0','#519ced','#84b9f3','#b6d5f8'];
  map.createPane('heat').style.zIndex=350;
  const heatRenderer=L.canvas({pane:'heat',padding:.3});
  const heatLayer=L.layerGroup();
  function buildHeat(period){
    heatLayer.clearLayers();let total=0;
    for(const [id,c] of Object.entries(DATA.cameras)){
      const cell=id==='000068'?5:1.5,sigma=cell*1.2,kx=111320*Math.cos(c.lat*rad),ky=111320;
      const pts=[];
      for(const clip of DATA.clips){
        if(clip.cam!==id||(period!=='all'&&clip.period!==period))continue;
        for(const p of clip.points)if(p.animal&&validPosition(p))pts.push({e:(p.lon-c.lon)*kx,n:(p.lat-c.lat)*ky,track:clip.id+p.track});
      }
      total+=pts.length;if(!pts.length)continue;
      const pad=3*sigma,minE=Math.min(...pts.map(p=>p.e))-pad,maxE=Math.max(...pts.map(p=>p.e))+pad,minN=Math.min(...pts.map(p=>p.n))-pad,maxN=Math.max(...pts.map(p=>p.n))+pad;
      const cells=[];let peak=0;
      for(let e=minE;e<maxE;e+=cell)for(let n=minN;n<maxN;n+=cell){
        const ce=e+cell/2,cn=n+cell/2;let density=0;const near=[];
        for(const p of pts){const d2=(p.e-ce)**2+(p.n-cn)**2;density+=Math.exp(-d2/(2*sigma*sigma));if(d2<=(2*sigma)**2)near.push(p);}
        if(density>peak)peak=density;cells.push({e,n,density,near});
      }
      for(const k of cells){
        const share=k.density/peak;if(share<.06)continue;
        const step=Math.min(HEAT_STEPS.length-1,Math.floor(share*HEAT_STEPS.length));
        const bounds=[[c.lat+k.n/ky,c.lon+k.e/kx],[c.lat+(k.n+cell)/ky,c.lon+(k.e+cell)/kx]];
        const animals=new Set(k.near.map(p=>p.track)).size;
        L.rectangle(bounds,{renderer:heatRenderer,stroke:false,fillColor:HEAT_STEPS[step],fillOpacity:.32+.1*step})
          .bindTooltip(`Camera ${id} · ${Math.round(share*100)}% of this camera's peak activity<br>${k.near.length} detections of ${animals} animal${animals===1?'':'s'} within ${fmt(2*sigma,0)} m`,{sticky:true})
          .addTo(heatLayer);
      }
    }
    $('heat-note').textContent=`Smoothed density of ${total} detections${period==='all'?'':` (${period} recordings)`} · scaled per camera · ${total?'5 m cells (field), 1.5 m (forest)':'no detections for this filter'}`;
  }
  $('heat-toggle').onchange=()=>{
    const on=$('heat-toggle').checked;$('heat-legend').hidden=!on;
    if(on){buildHeat($('heat-period').value);heatLayer.addTo(map);}else map.removeLayer(heatLayer);
  };
  $('heat-period').onchange=()=>buildHeat($('heat-period').value);

  /* ---------- Event log + export ---------- */
  const events=[],logged=new Set(),LIMIT=500;
  const typeText={seen:'Observed',moving:'Started moving',warning:'Too close'};
  function log(type,camera,clip,p,extra={}){
    const key=`${type}/${clip.id}/${p.track}`;
    if(logged.has(key))return;logged.add(key);
    const at=recordedAt(clip,p.t);
    events.unshift({type,camera,clip:clip.id,track:p.track,label:p.label||'animal',date:day(at),time:clock(at),t:p.t,R:p.R,sig:p.sig_rad,lat:p.lat,lon:p.lon,
      heading:p.prediction?.status==='moving'?p.prediction.heading_deg:null,speed:p.prediction?.speed_m_s??null,...extra});
    if(events.length>LIMIT)events.pop();
    dirty=true;
  }
  let dirty=true,lastListRender=0;
  function update(snapshots,alerts){
    for(const s of snapshots){
      if(!s.available)continue;
      for(const p of Monitoring.currentPoints(s.clip,s.time)){
        log('seen',s.camera,s.clip,p);
        if(p.prediction?.status==='moving')log('moving',s.camera,s.clip,p);
      }
    }
    for(const a of alerts.values()){const clip=feeds.get(a.camera)?.clip;if(clip&&clip.id===a.clip)log('warning',a.camera,clip,a.point);}
    $('log-count').textContent=events.length;
    // Keep the log below any proximity warnings (they stay top right).
    const toasts=$('toasts').offsetHeight;$('event-log').style.top=`${18+(toasts?toasts+10:0)}px`;
    if(dirty&&!$('event-log').hidden&&performance.now()-lastListRender>400)renderLog();
  }
  function renderLog(){
    dirty=false;lastListRender=performance.now();
    const filter=$('log-filter').value,shown=events.filter(e=>filter==='all'||e.type===filter).slice(0,150);
    // Session summary: distinct animals per species.
    const species=new Map();
    for(const e of events)if(e.type==='seen')species.set(e.label,(species.get(e.label)||0)+1);
    $('log-summary').innerHTML=species.size?[...species].sort((a,b)=>b[1]-a[1]).map(([l,n])=>`<span><b>${n}</b> ${esc(plural(n,l))}</span>`).join(''):'<span class="muted">No animals observed yet in this session.</span>';
    $('log-list').innerHTML=shown.length?shown.map((e,i)=>`<li class="log-${e.type}"><button data-i="${events.indexOf(e)}">
      <span class="log-kind">${e.type==='warning'?'⚠ ':e.type==='moving'?'➜ ':'● '}${typeText[e.type]}</span><span class="log-time">${e.time}</span>
      <span class="log-what">${esc(cap(e.label))} · camera ${e.camera} · ${fmt(e.R)} m${e.type==='moving'&&finite(e.heading)?` · heading ${fmt(e.heading,0)}° ${compass(e.heading)}`:''}</span></button></li>`).join('')
      :'<li class="muted log-empty">Nothing logged for this filter yet.</li>';
  }
  $('log-list').onclick=e=>{const b=e.target.closest('button[data-i]');if(!b)return;const ev=events[Number(b.dataset.i)];if(ev)openCamera(ev.camera,ev.track);};
  $('log-filter').onchange=renderLog;
  $('log-toggle').onclick=()=>{const panel=$('event-log');panel.hidden=!panel.hidden;$('log-toggle').setAttribute('aria-expanded',String(!panel.hidden));document.querySelector('.map-workspace').classList.toggle('log-open',!panel.hidden);if(!panel.hidden)renderLog();};
  $('log-close').onclick=()=>$('log-toggle').click();

  function download(name,header,rows){
    const cell=v=>v==null||(typeof v==='number'&&!finite(v))?'':/[",\n;]/.test(String(v))?`"${String(v).replace(/"/g,'""')}"`:String(v);
    const csv=[header,...rows].map(r=>r.map(cell).join(',')).join('\r\n');
    const url=URL.createObjectURL(new Blob(['﻿'+csv],{type:'text/csv;charset=utf-8'}));
    const a=Object.assign(document.createElement('a'),{href:url,download:name});document.body.append(a);a.click();a.remove();
    setTimeout(()=>URL.revokeObjectURL(url),1000);
  }
  const r=(v,d)=>finite(v)?Number(v.toFixed(d)):null;
  $('export-log').onclick=()=>download('flox_event_log.csv',
    ['event','date','recorded_time','camera','clip','track','species','distance_m','distance_sigma_m','lat','lon','heading_deg','speed_m_s','clip_offset_s'],
    [...events].reverse().map(e=>[typeText[e.type],e.date,e.time,e.camera,e.clip,e.track,e.label,r(e.R,1),r(e.sig,1),r(e.lat,6),r(e.lon,6),r(e.heading,0),r(e.speed,2),r(e.t,1)]));
  $('export-all').onclick=()=>download('flox_all_detections.csv',
    ['camera','clip','recorded_at','clip_offset_s','track','species','scientific_name','lat','lon','distance_m','bearing_deg','sigma_radial_m','sigma_tangential_m','motion_status','heading_deg','speed_m_s','camera_heading_deg','camera_heading_source'],
    DATA.clips.flatMap(clip=>clip.points.filter(p=>p.animal&&p.track).map(p=>{const at=recordedAt(clip,p.t),c=DATA.cameras[clip.cam];return [clip.cam,clip.id,`${day(at)} ${clock(at)}`,r(p.t,1),p.track,p.label,clip.species,r(p.lat,6),r(p.lon,6),r(p.R,1),r(p.bearing,1),r(p.sig_rad,1),r(p.sig_tan,1),p.prediction?.status,p.prediction?.status==='moving'?r(p.prediction.heading_deg,0):null,r(p.prediction?.speed_m_s,2),r(c.heading,1),c.heading_source];})));

  // Compact species name for chips: "deer (species uncertain)" -> "deer sp." (biological shorthand).
  const shortLabel=l=>l.replace(/\s*\(species uncertain\)/,' sp.');
  return {update,plural,cap,shortLabel};
})();
