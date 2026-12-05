const arrowKindText={confirmed:'Walking direction',facing:'Body direction (pose model: way the animal faces)',likely:'Likely direction',trend:'Direction from recent trend',held:'Last direction (animal not clearly moving now)'};
const arrowKindShort={facing:'facing',likely:'likely',trend:'recent trend'};
// Sahib's behaviour model: hidden state per detection from motion + head position (pose).
const behaviourText={grazing:'grazing',alert:'alert, head up',walking:'walking'};
const behaviourOf=p=>behaviourText[p?.behaviour?.state]||'';
// 90% zone: where the animal will be in 10 s with 90% probability (sampled futures). Drawn relative to the shown dot.
function drawZone(p,f,layer){
  if(!f?.zone?.length||!finite(f.origin_lat)||!finite(f.origin_lon))return;
  const shape=f.zone.map(([la,lo])=>[p.lat+la-f.origin_lat,p.lon+lo-f.origin_lon]),col=trackColor[p.track];
  L.polygon(shape,{color:col,weight:1,dashArray:'3 4',opacity:.6*(p.opacity??1),fillColor:col,fillOpacity:.07*(p.opacity??1)})
    .bindTooltip(`${esc(p.label||'Animal')} · 90% zone: where it is likely to be within 10 s<br>${behaviourOf(p)?`Now ${behaviourOf(p)} · `:''}chance it walks off within 10 s: ${Math.round(100*(f.walk_off_probability??0))}%`).addTo(layer);
}
function drawForecast(p,horizon,t,layer) {
  if(p.animal&&validPosition(p))drawZone(p,p.prediction,layer);
  const f=p.arrowPrediction??(p.prediction?.status==='moving'?p.prediction:null),fade=p.arrowPrediction?p.arrowAlpha:1;
  if (!p.animal || !p.track || !validPosition(p) || !f || !(fade>0)) return;
  const ending=f!==p.prediction||p.held,age=Math.max(0,t-p.t),col=trackColor[p.track];
  const heading=finite(p.heading)?p.heading:f.heading_deg;
  if(finite(heading)) {
    // Arrow starts at the edge of the animal dot; the cone shows the 1-sigma heading uncertainty.
    const stale=age>=horizon||ending,cone=Math.max(6,Math.min(60,finite(f.heading_sd_deg)?f.heading_sd_deg:25)),R=40,c=50;
    const ex=d=>c+R*Math.sin(d*rad),ey=d=>c-R*Math.cos(d*rad);
    const icon=L.divIcon({className:'direction-icon',iconSize:[100,100],iconAnchor:[50,50],html:
      `<svg width="100" height="100" viewBox="0 0 100 100" aria-hidden="true" style="opacity:${((stale?.45:1)*(p.opacity??1)*fade).toFixed(2)}"><g transform="rotate(${heading.toFixed(1)} 50 50)"><path d="M50 50L${ex(-cone).toFixed(1)} ${ey(-cone).toFixed(1)}A${R} ${R} 0 0 1 ${ex(cone).toFixed(1)} ${ey(cone).toFixed(1)}Z" fill="${col}" fill-opacity=".16" stroke="${col}" stroke-opacity=".45" stroke-width="1"/><path d="M50 41V20" stroke="#0b1712" stroke-width="7" stroke-linecap="round"/><path d="M50 41V20" stroke="${col}" stroke-width="3.5" stroke-linecap="round" ${stale?'stroke-dasharray="3 3"':''}/><path d="M50 8L59 22H41Z" fill="${col}" stroke="#0b1712" stroke-width="2" stroke-linejoin="round"/></g></svg>`});
    L.marker([p.lat,p.lon],{icon,zIndexOffset:1000,interactive:true}).bindTooltip(`${p.arrowKind&&p.arrowKind!=='confirmed'?arrowKindText[p.arrowKind]:stale?'Last predicted direction':'Predicted direction'} ${compass(heading)} · ${fmt(heading,0)}°${finite(f.heading_sd_deg)?` ± ${fmt(f.heading_sd_deg,0)}°`:''}<br>${p.arrowKind&&p.arrowKind!=='confirmed'?'Shown for orientation; weaker evidence than a confirmed direction':`${fmt(f.speed_m_s,2)} m/s · prediction ${fmt(age)} s old`}<br><span style="opacity:.7">Cone = direction uncertainty · arrow length is not distance</span>`).addTo(layer);
  }
  // The path continues the latest forecast from the animal's current (smoothed) position. It stays while the
  // next forecast also says "moving" and fades out once the forecast's target time has passed without one.
  if(ending||!p.forecast)return;
  if(!p.forecastContinuous&&age>=horizon)return;
  const fadePath=p.forecastContinuous?1:Math.min(1,(horizon-age)/.4);
  const points=p.forecast.filter(q=>finite(q.h)&&q.h<=horizon).sort((a,b)=>a.h-b.h).map(q=>({...q,lat:p.lat+q.dlat,lon:p.lon+q.dlon}));
  const tip=points.find(q=>q.h===horizon);
  if (!tip) return;
  const path=[[p.lat,p.lon],...points.map(q=>[q.lat,q.lon])];
  const tooltip=`${esc(p.label||'Animal')} · where it would be in ${horizon} s if it keeps moving like this<br>${fmt(heading,0)}° ${compass(heading)} · ${fmt(f.speed_m_s,2)} m/s<br>${finite(tip.major)?`Motion uncertainty (1σ): ${fmt(tip.major)} × ${fmt(tip.minor)} m<br>`:'Mean of sampled futures · dashed area = 90% zone in 10 s<br>'}<span style="opacity:.7">Map position incl. camera calibration: ±${fmt(tip.map)} m</span>`;
  L.polyline(path,{color:col,weight:3,dashArray:'7 6',opacity:fadePath}).bindTooltip(tooltip).addTo(layer);
  const area=ellipse(tip.lat,tip.lon,tip.major,tip.minor,tip.bearing);
  if(area.length) L.polygon(area,{color:col,weight:1,dashArray:'4 4',opacity:fadePath,fillOpacity:0.08*fadePath}).bindTooltip(tooltip).addTo(layer);
  L.circleMarker([tip.lat,tip.lon],{radius:4,color:col,weight:2,opacity:fadePath,fillColor:'#111',fillOpacity:fadePath}).bindTooltip(tooltip).addTo(layer);
}
function forecastCard(p,horizon,t) {
  const f=p.prediction,id=esc(p.track?p.track.split('-').pop():'–');
  if(!f) return `<div class="forecast-card" style="--track-color:${trackColor[p.track]||'#888'}">Track ${id}<strong>Forecast unavailable</strong><span class="forecast-note">No forecast data for this observation.</span></div>`;
  const moving=f.status==='moving'&&finite(f.heading_deg),target=(f.points||[]).find(q=>q.horizon_s===horizon);
  const age=Math.max(0,t-p.t),future=age<horizon;
  return `<div class="forecast-card" style="--track-color:${trackColor[p.track]||'#888'}">Track ${id} · observation ${fmt(p.t)} s
    <strong>${moving?`<span class="compass-arrow" style="transform:rotate(${f.heading_deg}deg)" aria-hidden="true">↑</span>${compass(f.heading_deg)} · ${fmt(f.heading_deg,0)}° ± ${fmt(f.heading_sd_deg,0)}°`:esc(statusText[f.status]||'Direction unavailable')}</strong>
    ${moving?`<div>${fmt(f.speed_m_s,2)} m/s${target&&finite(target.motion_sigma_major_m)?` · in ${horizon} s ±${fmt(target.motion_sigma_major_m)} m`:''}</div>`:''}
    ${p.behaviour?`<div>Behaviour: <b>${esc(behaviourOf(p))}</b> (${Math.round(100*p.behaviour.p)}%)${finite(f.walk_off_probability)?` · walks off within 10 s: ${Math.round(100*f.walk_off_probability)}%`:''}</div>`:''}
    <div class="forecast-note">${esc(statusDetail[f.status]||'No reliable forecast available.')}</div>
    <div class="muted">Observation age: ${fmt(age)} s${moving?` · ${future?`target t=${fmt(p.t+horizon)} s`:'Target time passed; showing last predicted direction'}`:''}</div>
    ${finite(f.walking_probability)&&f.status!=='insufficient_history'&&f.status!=='invalid'?`<div class="walk-meter" title="Probability that the animal is walking rather than standing or grazing"><span>Walking</span><i><b style="width:${Math.round(f.walking_probability*100)}%"></b></i><span>${Math.round(f.walking_probability*100)}%</span></div>`:''}
    ${finite(f.history_count)?`<div class="muted">${f.history_count} observations over ${fmt(f.history_span_s)} s</div>`:''}</div>`;
}

function fitCanvas(cv) {
  const r=window.devicePixelRatio||1,W=cv.clientWidth,H=cv.clientHeight,pw=Math.round(W*r),ph=Math.round(H*r);
  if(cv.width!==pw||cv.height!==ph){cv.width=pw;cv.height=ph;}
  const ctx=cv.getContext('2d');ctx.setTransform(r,0,0,r,0,0);ctx.clearRect(0,0,W,H);return [W,H,ctx];
}
// Direction arrow lying on the ground at the animal's feet. imageAngle is the projected ground heading.
function drawGroundArrow(ctx,foot,angleDeg,boxW,boxH,col,stale,W,H,compact) {
  const a=angleDeg*rad,dx=Math.cos(a),dy=Math.sin(a);
  const rx=Math.max(compact?6:9,Math.min(boxW*.45,compact?26:50)),ry=rx*.32;
  // Start at the edge of the ground ellipse so the arrow grows out of the animal's footprint.
  const edge=1/Math.sqrt((dx/rx)**2+(dy/ry)**2);
  const start=[foot[0]+dx*edge,foot[1]+dy*edge];
  let length=Math.max(compact?20:30,Math.min(boxH*.8,compact?48:95));
  const limitX=dx>0?(W-6-start[0])/dx:dx<0?(6-start[0])/dx:Infinity,limitY=dy>0?(H-6-start[1])/dy:dy<0?(6-start[1])/dy:Infinity;
  length=Math.max(0,Math.min(length,limitX,limitY));
  const head=compact?9:14,end=[start[0]+dx*length,start[1]+dy*length],shaftEnd=[end[0]-dx*head*.8,end[1]-dy*head*.8];
  ctx.save();ctx.globalAlpha*=stale?.5:1;ctx.lineCap='round';ctx.lineJoin='round';
  ctx.beginPath();ctx.ellipse(foot[0],foot[1],rx,ry,0,0,Math.PI*2);ctx.fillStyle=col+'33';ctx.fill();ctx.strokeStyle=col;ctx.lineWidth=1.5;ctx.stroke();
  if(length>head){
    if(stale)ctx.setLineDash([5,4]);
    for(const [c,w] of [['#0b1712',compact?6:8],[col,compact?3:4]]){ctx.strokeStyle=c;ctx.lineWidth=w;ctx.beginPath();ctx.moveTo(...start);ctx.lineTo(...shaftEnd);ctx.stroke();}
    ctx.setLineDash([]);
    const nx=-dy,ny=dx,w=head*.6;
    ctx.beginPath();ctx.moveTo(...end);ctx.lineTo(end[0]-dx*head+nx*w,end[1]-dy*head+ny*w);ctx.lineTo(end[0]-dx*head-nx*w,end[1]-dy*head-ny*w);ctx.closePath();
    ctx.fillStyle=col;ctx.fill();ctx.strokeStyle='#0b1712';ctx.lineWidth=1.5;ctx.stroke();
  }
  ctx.restore();
}
// Field camera: tree line from the Lantmäteriet orthophoto, projected with the camera calibration.
// Tick labels are true map distances from the camera, not estimates.
function drawTreeline(ctx,W,H,clip,compact) {
  const tl=(DATA.cameras[clip.cam]?.overlay||[]).find(o=>o.kind==='treeline');
  if(!tl||!document.getElementById('treeline-toggle')?.checked) return;
  ctx.save();ctx.lineCap='round';ctx.lineJoin='round';
  for(const [color,width] of [['rgba(0,0,0,.75)',compact?4:6],['#3cff3c',compact?2:3]]) {
    ctx.strokeStyle=color;ctx.lineWidth=width;ctx.beginPath();
    tl.pts.forEach(([u,v],i)=>i?ctx.lineTo(u*W,v*H):ctx.moveTo(u*W,v*H));ctx.stroke();
  }
  const ticks=compact?tl.ticks.filter((_,i)=>i%2===0):tl.ticks;
  ctx.font=`bold ${compact?10:13}px system-ui`;ctx.textAlign='center';
  for(const k of ticks) {
    const x=k.pt[0]*W,y=k.pt[1]*H,up=compact?10:20;
    ctx.strokeStyle='#3cff3c';ctx.lineWidth=compact?1.5:2;ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x,y-up);ctx.stroke();
    ctx.lineWidth=4;ctx.strokeStyle='#071812';ctx.strokeText(k.label,x,y-up-4);ctx.fillStyle='#3cff3c';ctx.fillText(k.label,x,y-up-4);
  }
  if(!compact) {
    ctx.textAlign='left';ctx.font='bold 13px system-ui';const t='Green: tree line from Lantmäteriet orthophoto · true distance';
    ctx.lineWidth=4;ctx.strokeStyle='#071812';ctx.strokeText(t,12,22);ctx.fillStyle='#3cff3c';ctx.fillText(t,12,22);
  }
  ctx.restore();
}

// Distance rings + bearing lines on the ground (EU-DEM terrain for the field camera). Expanded view only.
function drawRings(ctx,W,H,clip) {
  if(!document.getElementById('rings')?.checked) return;
  const overlay=DATA.cameras[clip.cam]?.overlay||[],placed=[];
  ctx.save();ctx.font='12px system-ui';ctx.lineJoin='round';
  for(const o of overlay){
    if(o.kind!=='ring'&&o.kind!=='bearing')continue;
    ctx.strokeStyle=o.kind==='bearing'?'rgba(255,255,255,.22)':o.major?'rgba(255,214,10,.9)':'rgba(255,214,10,.4)';
    ctx.lineWidth=o.kind==='ring'&&o.major?1.8:1;
    ctx.beginPath();o.pts.forEach(([u,v],i)=>i?ctx.lineTo(u*W,v*H):ctx.moveTo(u*W,v*H));ctx.stroke();
    if(o.kind!=='ring')continue;
    for(const target of o.major?[.5,.35,.65,.22,.78]:[.5,.65,.35]){  // try spots along the ring until a free one
      const [u,v]=o.pts.reduce((a,b)=>Math.abs(b[0]-target)<Math.abs(a[0]-target)?b:a);
      const x=u*W+4,y=v*H-3,w=ctx.measureText(o.label).width;
      if(placed.some(r=>x<r.x+r.w+6&&r.x<x+w+6&&Math.abs(r.y-y)<15))continue;
      placed.push({x,y,w});ctx.lineWidth=3;ctx.strokeStyle='rgba(0,0,0,.7)';ctx.strokeText(o.label,x,y);
      ctx.fillStyle=o.major?'#ffd60a':'rgba(255,214,10,.75)';ctx.fillText(o.label,x,y);break;
    }
  }
  ctx.restore();
}
// Sahib's "map in camera": map results projected back onto the ground in the video. Trail of the feet,
// 1σ position ellipse, the computed distance as an arc through the animal, the behaviour model's walking
// path and (selected animal) its 90% zone at 10 s. Expanded view only.
function drawMapInCamera(ctx,W,H,clip,t,points) {
  if(!document.getElementById('mic')?.checked) return;
  const path=l=>{ctx.beginPath();l.forEach(([u,v],i)=>i?ctx.lineTo(u*W,v*H):ctx.moveTo(u*W,v*H));};
  for(const p of points){
    const col=trackColor[p.track]||'#888888',ov=p.observed?.ov||p.ov;
    ctx.save();ctx.globalAlpha=p.opacity??1;ctx.lineJoin=ctx.lineCap='round';
    const trail=(Monitoring.tracks(clip).get(p.track)||[]).filter(q=>q.t<=t).map(q=>[q.bbox[0]+q.bbox[2]/2,q.bbox[1]+q.bbox[3]]);
    trail.push([p.bbox[0]+p.bbox[2]/2,p.bbox[1]+p.bbox[3]]);
    if(trail.length>1){ctx.strokeStyle='rgba(0,0,0,.5)';ctx.lineWidth=4;path(trail);ctx.stroke();ctx.strokeStyle=col;ctx.lineWidth=2;path(trail);ctx.stroke();
      ctx.fillStyle=col;for(const [u,v] of trail.slice(0,-1)){ctx.beginPath();ctx.arc(u*W,v*H,2.2,0,2*Math.PI);ctx.fill();}}
    if(ov){
      if(p.track===selectedTrack)for(const l of ov.zone||[]){path(l);ctx.fillStyle=col;ctx.globalAlpha=(p.opacity??1)*.08;ctx.fill();
        ctx.globalAlpha=p.opacity??1;ctx.setLineDash([3,4]);ctx.strokeStyle=col;ctx.lineWidth=1.2;ctx.stroke();ctx.setLineDash([]);}
      for(const l of ov.ell||[]){path(l);ctx.fillStyle=col;ctx.globalAlpha=(p.opacity??1)*.16;ctx.fill();ctx.globalAlpha=p.opacity??1;ctx.strokeStyle=col;ctx.lineWidth=1.4;ctx.stroke();}
      ctx.setLineDash([6,4]);ctx.lineWidth=2;ctx.strokeStyle=col;for(const l of ov.arc||[]){path(l);ctx.stroke();}ctx.setLineDash([]);
      if(forecastBox.checked)for(const l of ov.path||[]){
        ctx.strokeStyle='rgba(0,0,0,.55)';ctx.lineWidth=5;path(l);ctx.stroke();ctx.strokeStyle='#fff';ctx.lineWidth=2.5;ctx.setLineDash([2,5]);path(l);ctx.stroke();ctx.setLineDash([]);
        const [u,v]=l.at(-1);ctx.beginPath();ctx.arc(u*W,v*H,4,0,2*Math.PI);ctx.fillStyle='#fff';ctx.fill();
      }
    }
    ctx.restore();
  }
}

function drawCamera(cv,clip,t,compact=false) {
  const [W,H,ctx]=fitCanvas(cv),horizon=Number(horizonSelect.value);
  if(!compact)drawRings(ctx,W,H,clip);
  drawTreeline(ctx,W,H,clip,compact);
  const points=Monitoring.displayPoints(clip,t).sort((a,b)=>(a.track===selectedTrack)-(b.track===selectedTrack));
  if(!compact)drawMapInCamera(ctx,W,H,clip,t,points);
  for(const p of points) {
    const [x,y,w,h]=p.bbox,X=x*W,Y=y*H,BW=w*W,BH=h*H,col=trackColor[p.track]||'#888888',selected=!compact&&p.track===selectedTrack;
    const f=p.prediction,arrow=p.arrowPrediction,moving=!!arrow&&p.arrowAlpha>0&&finite(p.heading),stale=p.held||(t-p.t>=horizon&&!p.forecastContinuous);
    ctx.save();ctx.globalAlpha=p.opacity;ctx.lineJoin='round';
    ctx.strokeStyle='rgba(0,0,0,.55)';ctx.lineWidth=(selected?4:2)+2;ctx.strokeRect(X,Y,BW,BH);
    ctx.strokeStyle=col;ctx.lineWidth=selected?4:2;ctx.strokeRect(X,Y,BW,BH);
    if(forecastBox.checked&&moving&&finite(p.imageAngle)){ctx.save();ctx.globalAlpha*=p.arrowAlpha;drawGroundArrow(ctx,[X+BW/2,Y+BH],p.imageAngle,BW,BH,col,stale,W,H,compact);ctx.restore();}
    else{ctx.beginPath();ctx.arc(X+BW/2,Y+BH,compact?3:4,0,2*Math.PI);ctx.fillStyle=col;ctx.fill();}
    const lbl=`${p.label||clip.label} · ${fmt(p.R)} m`;
    const beh=behaviourOf(p);
    const sub=moving?(p.held?`Last direction ${compass(p.heading)} · now ${beh||(statusText[f.status]||'').toLowerCase()}`:p.arrowKind==='facing'?`Facing ${compass(p.heading)}${beh?` · ${beh}`:''}`:arrowKindShort[p.arrowKind]?`Heading ${compass(p.heading)} ${fmt(p.heading,0)}° · ${arrowKindShort[p.arrowKind]}`:`${stale?'Last: ':''}Walking ${compass(p.heading)} ${fmt(p.heading,0)}° · ${fmt(arrow.speed_m_s,2)} m/s`):(beh?beh[0].toUpperCase()+beh.slice(1):f?statusText[f.status]||'Direction unavailable':'');
    const big=compact?11:13,small=compact?9.5:11;
    ctx.font=`bold ${big}px system-ui`;const wl=ctx.measureText(lbl).width;ctx.font=`${small}px system-ui`;const ws=sub?ctx.measureText(sub).width:0;
    const bw=Math.max(wl,ws)+10,bh=sub?big+small+9:big+7;
    const lx=Math.max(3,Math.min(W-bw-3,X)),ly=Y-bh-4<3?Math.min(H-bh-3,Y+BH+(compact?14:22)):Y-bh-4;
    ctx.fillStyle='rgba(7,24,18,.88)';ctx.beginPath();ctx.roundRect(lx,ly,bw,bh,4);ctx.fill();
    ctx.fillStyle=col;ctx.font=`bold ${big}px system-ui`;ctx.fillText(lbl,lx+5,ly+big+2);
    if(sub){ctx.fillStyle='#fff';ctx.font=`${small}px system-ui`;ctx.fillText(sub,lx+5,ly+big+small+5);}
    ctx.restore();
  }
}

function mapReference(p){
  if(!p||!finite(p.R_map)) return '';
  return `<div class="map-ref"><p class="eyebrow">MAP REFERENCE · LANTMÄTERIET TREE LINE</p><div class="terrain-stats"><span><b>${fmt(p.D_treeline,0)} m</b> true distance to tree line in this view</span><span><b>${fmt(p.R_map)} m</b> map-anchored range</span><span><b>${fmt(p.H_map,2)} m</b> animal height from map</span></div><p class="muted">The angle between the animal's feet and the tree line above it, plus the tree line's true distance and height, gives the range without using the species size prior. Still assumes the ${fmt(DATA.cameras['000068'].height,2)} m mounting height.</p></div>`;
}
function renderTerrain(active){
  const box=document.getElementById('terrain-profile');
  if(!active?.terrain){box.innerHTML=`<p class="muted">${active?'Forest camera: a flat ground model is used. The 25 m elevation grid cannot resolve the forest floor reliably.':'Select a recent animal observation to inspect its terrain profile.'}</p>`;return;}
  const p=active,profile=p.terrain,samples=profile.samples;
  const low=Math.min(-1,...samples.map(s=>s[1]))-.5,high=Math.max(profile.camera_height,...samples.map(s=>s[1]))+.5,maxD=samples.at(-1)[0];
  const X=d=>40+d/maxD*600,Y=z=>155-(z-low)/(high-low)*125;
  const path=samples.map((s,i)=>`${i?'L':'M'}${X(s[0]).toFixed(1)},${Y(s[1]).toFixed(1)}`).join(' ');
  const tx=X(profile.distance),ty=Y(profile.target_z);
  box.innerHTML=`<svg viewBox="0 0 680 190" role="img" aria-label="Terrain profile between camera and selected animal"><path d="${path} L640,155 L40,155Z" fill="#123d39"/><path d="${path}" fill="none" stroke="#65e9c2" stroke-width="3"/><path d="M40,${Y(0)}H640" stroke="#728c9c" stroke-dasharray="5 5"/><path d="M40,${Y(profile.camera_height)}L${tx},${ty}" stroke="#ffd478" stroke-width="2"/><circle cx="40" cy="${Y(profile.camera_height)}" r="5" fill="#ffd478"/><circle cx="${tx}" cy="${ty}" r="6" fill="${trackColor[p.track]}"/><text x="45" y="18" fill="#ffd478">Camera · ${profile.camera_height.toFixed(2)} m above ground</text><text x="40" y="178" fill="#9ab3be">0 m</text><text x="570" y="178" fill="#9ab3be">${maxD.toFixed(0)} m range</text><text x="380" y="18" fill="#65e9c2">Animal ground: ${profile.target_z>0?'+':''}${profile.target_z.toFixed(1)} m</text></svg><div class="terrain-stats"><span><b>${fmt(p.R_ground)} m</b> terrain intersection</span><span><b>${fmt(p.R_size)} m</b> body-size estimate</span><span><b>${Math.round(p.w_ground*100)}%</b> ground contribution</span></div><p class="muted">EU-DEM · 25 m resolution · heights relative to camera ground. Gold = sightline; dashed = flat-ground reference. Vertical scale exaggerated. Terrain informs localisation; it does not prove which route the animal will choose.</p>`+mapReference(p);
}
