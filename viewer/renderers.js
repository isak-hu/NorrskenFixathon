function drawForecast(p,horizon,t,layer) {
  const f=p.prediction;
  if (!p.animal || !p.track || !validPosition(p) || f?.status!=='moving') return;
  const age=Math.max(0,t-p.t),col=trackColor[p.track];
  if(finite(f.heading_deg)) {
    const label=age>=horizon?'Last predicted direction':'Predicted direction';
    const icon=L.divIcon({className:'direction-icon',iconSize:[96,96],iconAnchor:[48,48],html:
      `<svg width="96" height="96" viewBox="0 0 96 96" aria-hidden="true"><g transform="rotate(${f.heading_deg} 48 48)"><path d="M48 48V9M34 25L48 9L62 25" fill="none" stroke="#101b17" stroke-width="10" stroke-linecap="round" stroke-linejoin="round"/><path d="M48 48V9M34 25L48 9L62 25" fill="none" stroke="${col}" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/></g></svg><div class="direction-label">${label}<br>${compass(f.heading_deg)} · ${fmt(f.heading_deg,0)}° · ${fmt(age)} s old</div>`});
    L.marker([p.lat,p.lon],{icon,zIndexOffset:1000}).bindTooltip('Direction arrow only; arrow length does not represent distance.').addTo(layer);
  }
  // +h is relative to the observation. Do not depict an expired target as future.
  if(age>=horizon)return;
  const points=(f.points||[]).filter(q=>finite(q.horizon_s)&&q.horizon_s<=horizon&&validPosition(q)).sort((a,b)=>a.horizon_s-b.horizon_s);
  const tip=points.find(q=>q.horizon_s===horizon);
  if (!tip) return;
  const origin=finite(f.origin_lat)&&finite(f.origin_lon)?[f.origin_lat,f.origin_lon]:[p.lat,p.lon];
  const path=[origin,...points.map(q=>[q.lat,q.lon])];
  const tooltip=`${esc(p.track)} · predicted position at t=${fmt(p.t+horizon)} s (${fmt(horizon-age)} s ahead)<br>${fmt(f.heading_deg,0)}° ${finite(f.heading_deg)?compass(f.heading_deg):''} · ${fmt(f.speed_m_s,2)} m/s<br>Estimated 1σ axes: ${fmt(tip.sigma_major_m)} × ${fmt(tip.sigma_minor_m)} m`;
  L.polyline(path,{color:col,weight:3,dashArray:'7 6'}).bindTooltip(tooltip).addTo(layer);
  const area=ellipse(tip.lat,tip.lon,tip.sigma_major_m,tip.sigma_minor_m,tip.ellipse_bearing_deg);
  if(area.length) L.polygon(area,{color:col,weight:1,dashArray:'4 4',fillOpacity:0.08}).bindTooltip(tooltip).addTo(layer);
  L.circleMarker([tip.lat,tip.lon],{radius:4,color:col,weight:2,fillColor:'#111',fillOpacity:1}).bindTooltip(tooltip).addTo(layer);
  if(finite(f.heading_deg)&&finite(f.speed_m_s)&&f.speed_m_s>0) {
    const head=Math.max(0.15,Math.min(2,f.speed_m_s*horizon*0.25));
    L.polyline([move(tip.lat,tip.lon,f.heading_deg+155,head),[tip.lat,tip.lon],move(tip.lat,tip.lon,f.heading_deg-155,head)],{color:col,weight:3}).addTo(layer);
  }
}
function forecastCard(p,horizon,t) {
  const f=p.prediction,id=esc(p.track?p.track.split('-').pop():'–');
  if(!f) return `<div class="forecast-card" style="--track-color:${trackColor[p.track]||'#888'}">Track ${id}<strong>Forecast unavailable</strong><span class="forecast-note">No forecast data for this observation.</span></div>`;
  const moving=f.status==='moving'&&finite(f.heading_deg),target=(f.points||[]).find(q=>q.horizon_s===horizon);
  const age=Math.max(0,t-p.t),future=age<horizon;
  return `<div class="forecast-card" style="--track-color:${trackColor[p.track]||'#888'}">Track ${id} · observation ${fmt(p.t)} s
    <strong>${moving?`<span class="compass-arrow" style="transform:rotate(${f.heading_deg}deg)" aria-hidden="true">↑</span>${compass(f.heading_deg)} · ${fmt(f.heading_deg,0)}° ± ${fmt(f.heading_sd_deg,0)}°`:esc(statusText[f.status]||'Direction unavailable')}</strong>
    ${moving?`<div>${fmt(f.speed_m_s,2)} m/s${target?` · uncertainty ±${fmt(target.sigma_major_m)} m`:''}</div>`:''}
    <div class="forecast-note">${esc(statusDetail[f.status]||'No reliable forecast available.')}</div>
    <div class="muted">Observation age: ${fmt(age)} s${moving?` · ${future?`target t=${fmt(p.t+horizon)} s`:'Target time passed; showing last predicted direction'}`:''}</div>
    <div class="muted">${finite(f.history_count)?f.history_count:0} observations over ${fmt(f.history_span_s)} s</div></div>`;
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

function drawCamera(cv,clip,t,compact=false) {
  const W=cv.width=cv.clientWidth,H=cv.height=cv.clientHeight,ctx=cv.getContext('2d');
  ctx.clearRect(0,0,W,H);
  drawTreeline(ctx,W,H,clip,compact);
  ctx.lineWidth=2;
  for(const p of Monitoring.currentPoints(clip,t)) {
    const [x,y,w,h]=p.bbox;ctx.strokeStyle=ctx.fillStyle=p.animal?(trackColor[p.track]||'#888'):'#888';
    ctx.lineWidth=p.track===selectedTrack?4:2;ctx.strokeRect(x*W,y*H,w*W,h*H);
    ctx.beginPath();ctx.arc((x+w/2)*W,(y+h)*H,4,0,2*Math.PI);ctx.fill();
    ctx.lineWidth=3;ctx.strokeStyle='rgba(0,0,0,.7)';
    const f=p.animal?p.prediction:null;
    if(forecastBox.checked&&f?.status==='moving'&&Array.isArray(f.camera_direction)&&f.camera_direction.every(finite)) {
      // A fixed screen-length glyph conveys projected direction, not distance.
      const start=[(x+w/2)*W,(y+h)*H],desiredLength=Math.max(42,Math.min(82,W*.11));
      const [dx,dy]=f.camera_direction;
      // Shorten the shaft at image edges without changing its direction.
      const limitX=dx>0?(W-4-start[0])/dx:dx<0?(4-start[0])/dx:Infinity;
      const limitY=dy>0?(H-4-start[1])/dy:dy<0?(4-start[1])/dy:Infinity;
      const length=Math.max(0,Math.min(desiredLength,limitX,limitY));
      const end=[start[0]+dx*length,start[1]+dy*length];
      const angle=Math.atan2(end[1]-start[1],end[0]-start[0]);
      ctx.save();ctx.lineCap='round';ctx.lineJoin='round';
      ctx.beginPath();ctx.arc(...start,6,0,Math.PI*2);ctx.fillStyle=trackColor[p.track]||'#7ee0c2';ctx.fill();ctx.strokeStyle='#101b17';ctx.lineWidth=2;ctx.stroke();
      for(const [color,width] of [['#101b17',8],[trackColor[p.track]||'#7ee0c2',4]]) {
        ctx.strokeStyle=color;ctx.lineWidth=width;ctx.beginPath();ctx.moveTo(...start);ctx.lineTo(...end);
        ctx.moveTo(end[0]-13*Math.cos(angle-.6),end[1]-13*Math.sin(angle-.6));ctx.lineTo(...end);ctx.lineTo(end[0]-13*Math.cos(angle+.6),end[1]-13*Math.sin(angle+.6));ctx.stroke();
      }
      const arrowLabel=`${t-p.t>=Number(horizonSelect.value)?'Last prediction':'Predicted'} ${compass(f.heading_deg)} · ${fmt(f.heading_deg,0)}°`;
      ctx.font='bold 12px system-ui';ctx.lineWidth=4;ctx.strokeStyle='#101b17';ctx.fillStyle='#fff';
      const tx=Math.max(4,Math.min(W-150,end[0]+8)),ty=Math.max(15,Math.min(H-5,end[1]+18));
      ctx.strokeText(arrowLabel,tx,ty);ctx.fillText(arrowLabel,tx,ty);ctx.restore();
    }
    const animal=p.animal?(p.label||clip.label):'Excluded detection';
    const lbl=`${animal} · ${fmt(p.R)} m`,sub=f?.status==='moving'&&finite(f.heading_deg)?`${compass(f.heading_deg)} ${fmt(f.heading_deg,0)}° · ${fmt(f.speed_m_s,2)} m/s`:(f?statusText[f.status]||'Direction unavailable':'');
    ctx.font='bold 13px system-ui';const labelX=Math.max(4,Math.min(W-ctx.measureText(lbl).width-8,x*W)),labelY=Math.max(30,y*H-17);
    ctx.fillStyle='#071812e8';ctx.fillRect(labelX-4,labelY-15,Math.min(W-8,ctx.measureText(lbl).width+8),33);
    ctx.fillStyle=p.animal?(trackColor[p.track]||'#eee'):'#aaa';ctx.fillText(lbl,labelX,labelY);
    ctx.font='11px system-ui';ctx.fillStyle='#fff';ctx.fillText(sub,labelX,labelY+14);
    ctx.lineWidth=2;ctx.strokeStyle=ctx.fillStyle;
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
