/* Three independent recorded feeds, sharing one inspection view and map. */
const $=id=>document.getElementById(id), finite=Number.isFinite;
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt=(n,d=1)=>finite(n)?n.toFixed(d):'—';
const compass=b=>['N','NE','E','SE','S','SW','W','NW'][Math.round(b/45)%8];
const validPosition=p=>finite(p.lat)&&finite(p.lon);
const rad=Math.PI/180;
function move(lat,lon,b,d){return [lat+Math.cos(b*rad)*d/111320,lon+Math.sin(b*rad)*d/(111320*Math.cos(lat*rad))];}
function ellipse(lat,lon,major,minor,b){
  if(![lat,lon,major,minor,b].every(finite))return [];
  return Array.from({length:48},(_,i)=>{const a=i/48*Math.PI*2,n=major*Math.cos(a),e=minor*Math.sin(a);return move(lat,lon,b+Math.atan2(e,n)/rad,Math.hypot(n,e));});
}
const statusText={moving:'Moving',stationary:'Stationary',uncertain:'Direction uncertain',insufficient_history:'Gathering observations',invalid:'Position unavailable'};
const statusDetail={moving:'Recent motion supports this direction.',stationary:'No clear movement above position noise.',uncertain:'Motion is too uncertain for a direction arrow.',insufficient_history:'More recent observations are needed.',invalid:'No reliable position is available.'};
const palette=['#ffd478','#81e9c5','#a4bcff','#f5a9df','#c4f18e'],trackColor={};
DATA.clips.flatMap(c=>c.points).forEach(p=>{if(p.track&&!trackColor[p.track])trackColor[p.track]=palette[Object.keys(trackColor).length%palette.length];});
const forecastBox=$('forecast'),horizonSelect=$('horizon'),dialog=$('camera-dialog'),detailVideo=$('detail-video');
let selectedTrack=null,selectedCamera=null,playing=true,activeAlerts=new Map(),lastAlertKeys='',lastRender=0;
let replayContext={lighting:'day',period:'afternoon',minute:15*60};
const feeds=new Map(),fovs=new Map(),alertNodes=new Map(),cameraPins=new Map();
const map=L.map('map',{maxZoom:20,minZoom:12,zoomControl:false});
// Cached satellite patches sit below the online tiles: they only show when tiles are unavailable (offline demo).
map.createPane('offline').style.zIndex=150;
map.createPane('labels').style.zIndex=320;map.getPane('labels').style.pointerEvents='none';
const esri='https://server.arcgisonline.com/ArcGIS/rest/services/';
const basemaps={
  satellite:L.layerGroup([
    L.tileLayer(esri+'World_Imagery/MapServer/tile/{z}/{y}/{x}',{maxNativeZoom:18,maxZoom:21,attribution:'Imagery © Esri, Maxar, Earthstar Geographics'}),
    L.tileLayer(esri+'Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}',{maxNativeZoom:19,maxZoom:21,pane:'labels'}),
  ]),
  map:L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',{maxNativeZoom:19,maxZoom:21,attribution:'© OpenStreetMap contributors'}),
};
let basemapName='satellite';basemaps.satellite.addTo(map);
const animalLayer=L.layerGroup().addTo(map),terrainLayer=L.layerGroup().addTo(map);
const cameraBounds=[];
for(const [id,c] of Object.entries(DATA.cameras)){
  cameraBounds.push([c.lat,c.lon]);
  if(c.basemap)L.imageOverlay(c.basemap.url,c.basemap.bounds,{pane:'offline'}).addTo(map);
  const range=id==='000068'?150:40;
  const wedge=[[c.lat,c.lon],...Array.from({length:23},(_,i)=>move(c.lat,c.lon,c.heading-55+i*5,range))];
  fovs.set(id,L.polygon(wedge,{color:'#9ddab9',weight:1,fillOpacity:.08}).bindTooltip(`Camera ${id} · approximate field of view`).on('click',()=>openCamera(id)).addTo(map));
  cameraPins.set(id,L.marker([c.lat,c.lon],{icon:L.divIcon({className:`camera-pin ${Math.sin(c.heading*rad)>0?'label-left':''}`,iconSize:[18,18],iconAnchor:[9,9],html:`<i></i><span>Camera ${id}</span>`}),title:`Open camera ${id}`,keyboard:true,zIndexOffset:1500}).on('click',()=>openCamera(id)).addTo(map));
}
// Field camera: Lantmäteriet tree line on the map, with true-distance rays every 15° of bearing.
const treelineLayer=L.layerGroup().addTo(map);
for(const [id,c] of Object.entries(DATA.cameras)){
  if(!c.treeline?.length)continue;
  L.polyline(c.treeline.map(q=>[q[0],q[1]]),{color:'#3cff3c',weight:3,opacity:.95})
    .bindTooltip('Tree line traced from the Lantmäteriet orthophoto (0.25 m/px)').addTo(treelineLayer);
  for(const q of c.treeline){
    if(Math.abs(q[3]%15)>0.26)continue;
    L.polyline([[c.lat,c.lon],[q[0],q[1]]],{color:'#3cff3c',weight:1,dashArray:'4 6',opacity:.8,interactive:false}).addTo(treelineLayer);
    L.marker([q[0],q[1]],{interactive:false,icon:L.divIcon({className:'treeline-label',iconSize:null,html:`${Math.round(q[2])} m`})}).addTo(treelineLayer);
  }
}
$('treeline-toggle').onchange=()=>$('treeline-toggle').checked?treelineLayer.addTo(map):map.removeLayer(treelineLayer);
function overview(){map.fitBounds(cameraBounds,{paddingTopLeft:[70,90],paddingBottomRight:[340,100],maxZoom:18});}
overview();
// Google Maps-style stack in the bottom-right corner (Leaflet inserts later bottom controls above earlier ones).
L.control.scale({position:'bottomright',imperial:false}).addTo(map);
function mapButton(html,title,onclick,className=''){
  const control=L.control({position:'bottomright'});
  control.onAdd=()=>{const b=L.DomUtil.create('button',`map-button ${className}`);b.type='button';b.innerHTML=html;b.title=title;b.setAttribute('aria-label',title);L.DomEvent.disableClickPropagation(b);b.onclick=()=>onclick(b);return b;};
  return control.addTo(map);
}
mapButton('<svg viewBox="0 0 24 24" width="20" height="20"><circle cx="12" cy="12" r="3.2" fill="currentColor"/><path d="M12 2v4M12 18v4M2 12h4M18 12h4" stroke="currentColor" stroke-width="2"/><circle cx="12" cy="12" r="7" fill="none" stroke="currentColor" stroke-width="2"/></svg>','Show all cameras',overview);
mapButton('<span class="layer-thumb"></span><span class="layer-name">Map</span>','Switch between satellite and map view',b=>{
  map.removeLayer(basemaps[basemapName]);basemapName=basemapName==='satellite'?'map':'satellite';basemaps[basemapName].addTo(map);
  map.getPane('offline').style.display=basemapName==='satellite'?'':'none';
  b.classList.toggle('to-satellite',basemapName==='map');b.querySelector('.layer-name').textContent=basemapName==='satellite'?'Map':'Satellite';
},'layer-button');
L.control.zoom({position:'bottomright'}).addTo(map);

function playVideo(video){
  if(!playing)return;
  const promise=video.play();
  if(promise)promise.catch(()=>{if(playing&&video.paused){$('play-all').textContent='Play all';}});
}
function setPlaying(value){
  playing=value;
  for(const f of feeds.values())value?playVideo(f.video):f.video.pause();
  if(dialog.open)value?playVideo(detailVideo):detailVideo.pause();
  $('play-all').textContent=$('detail-play').textContent=value?'Pause all':'Play all';
}
$('play-all').onclick=()=>setPlaying(!playing||[...feeds.values()].some(f=>f.video.paused));
$('detail-play').onclick=()=>setPlaying(!playing);
function createFeed(camera){
  const card=document.createElement('article');card.className='feed-card';
  card.innerHTML=`<div class="feed-header"><strong>Camera ${camera}</strong><span class="feed-alert" hidden>⚠ Animal close</span><span class="feed-status"></span></div><button class="feed-open" aria-label="Open camera ${camera}"><video muted playsinline loop preload="auto"></video><canvas aria-hidden="true"></canvas><span class="expand-label">Expand ↗</span></button><div class="feed-footer"><span class="feed-count"></span><span class="feed-clock"></span></div>`;
  $('feeds').append(card);
  const f={camera,card,video:card.querySelector('video'),canvas:card.querySelector('canvas'),status:card.querySelector('.feed-status'),alert:card.querySelector('.feed-alert'),count:card.querySelector('.feed-count'),clock:card.querySelector('.feed-clock'),lastTime:0};
  f.video.muted=true;f.video.loop=true;
  card.querySelector('button').onclick=()=>openCamera(camera);
  f.video.addEventListener('loadedmetadata',()=>{f.video.currentTime=Math.min(f.pendingTime||0,Math.max(0,f.video.duration-.1));playVideo(f.video);});
  f.video.addEventListener('error',()=>{f.status.textContent='Recording could not be loaded. Select another recording in the expanded view.';f.failed=true;});
  feeds.set(camera,f);return f;
}
for(const camera of Object.keys(DATA.cameras))createFeed(camera);
function setClip(f,clip,matched=true){
  f.clip=clip;f.failed=false;f.lastTime=0;f.pendingTime=0;
  f.statusLong=matched?`${clip.period} · ${clip.time.replace('T',' ')}`:`No ${replayContext.lighting} recording available · showing ${clip.period}`;
  f.status.textContent=matched?`${clip.period} · ${clip.time.slice(11,16)}`:`No ${replayContext.lighting} clip · ${clip.period}`;
  f.status.title=f.statusLong;f.fallback=!matched;
  f.status.classList.toggle('fallback',!matched);
  f.video.src=clip.video;f.video.playbackRate=Number($('speed').value);f.video.load();
}
function configureFeeds(context,explicit=null){
  replayContext=context;activeAlerts.clear();
  for(const f of feeds.values()){
    const choice=CameraSelection.choose(DATA.clips,f.camera,context);
    const clip=explicit?.cam===f.camera?explicit:choice.clip;
    setClip(f,clip,clip.lighting===context.lighting);
  }
  if(selectedCamera&&dialog.open)loadDetail();
}
configureFeeds(replayContext);
$('mode').onchange=()=>{const period=$('mode').value;configureFeeds({lighting:period==='night'?'night':'day',period,minute:period==='morning'?8*60:period==='night'?23*60:15*60});};

function highlightCamera(){
  for(const [id,f] of feeds)f.card.classList.toggle('selected',id===selectedCamera);
  for(const [id,shape] of fovs)shape.setStyle({weight:id===selectedCamera?3:1,fillOpacity:id===selectedCamera?.2:.06,color:id===selectedCamera?'#d4ffe5':'#9ddab9'});
}
function loadDetail(){
  const f=feeds.get(selectedCamera),clip=f.clip;
  $('detail-title').textContent=`Camera ${selectedCamera}`;
  $('detail-recording').textContent=`${clip.period} recording · ${clip.time.replace('T',' ')} · ${clip.label}`;
  $('detail-clip').innerHTML=DATA.clips.filter(c=>c.cam===selectedCamera).map(c=>`<option value="${esc(c.id)}">${esc(c.period)} · ${esc(c.time.replace('T',' '))}</option>`).join('');
  $('detail-clip').value=clip.id;
  $('detail-notice').textContent=f.fallback?f.statusLong:'Select an animal box to inspect its direction and terrain. Replay controls affect all three cameras.';
  $('next-prediction').disabled=!clip.points.some(p=>p.prediction?.status==='moving');
  detailVideo.src=clip.video;detailVideo.playbackRate=Number($('speed').value);detailVideo.loop=true;detailVideo.load();
}
detailVideo.addEventListener('loadedmetadata',()=>{const f=feeds.get(selectedCamera);if(!f||!dialog.open)return;detailVideo.currentTime=f.video.currentTime;playVideo(detailVideo);});
function openCamera(camera,track=null){
  const changed=selectedCamera!==camera||!dialog.open;
  selectedCamera=camera;selectedTrack=track;highlightCamera();
  if(!dialog.open)dialog.showModal();
  if(changed)loadDetail();
  renderDetail();
}
$('close-detail').onclick=()=>dialog.close();
dialog.addEventListener('close',()=>detailVideo.pause());
dialog.addEventListener('click',e=>{if(e.target===dialog){const r=dialog.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)dialog.close();}});
$('detail-clip').onchange=()=>{const clip=DATA.clips.find(c=>c.id===$('detail-clip').value);selectedTrack=null;$('mode').value=clip.period;configureFeeds(CameraSelection.context(clip),clip);};
function seekAll(time){
  activeAlerts.clear();
  for(const f of feeds.values()){f.pendingTime=time;if(f.video.readyState>=1)f.video.currentTime=Math.min(time,Math.max(0,f.video.duration-.1));f.lastTime=time;}
  if(dialog.open&&detailVideo.readyState>=1)detailVideo.currentTime=Math.min(time,Math.max(0,detailVideo.duration-.1));
}
$('detail-seek').oninput=()=>{setPlaying(false);seekAll(Number($('detail-seek').value));};
$('next-prediction').onclick=()=>{const f=feeds.get(selectedCamera),points=f.clip.points.filter(p=>p.prediction?.status==='moving').sort((a,b)=>a.t-b.t);const point=points.find(p=>p.t>f.video.currentTime+.1)||points[0];if(point){selectedTrack=point.track;setPlaying(false);seekAll(point.t);}};
$('speed').onchange=()=>{for(const f of feeds.values())f.video.playbackRate=Number($('speed').value);detailVideo.playbackRate=Number($('speed').value);};
detailVideo.onclick=e=>{const f=feeds.get(selectedCamera),r=detailVideo.getBoundingClientRect(),x=(e.clientX-r.left)/r.width,y=(e.clientY-r.top)/r.height;const p=Monitoring.currentPoints(f.clip,detailVideo.currentTime).find(p=>{const [a,b,w,h]=p.bbox;return x>=a-.015&&x<=a+w+.015&&y>=b-.015&&y<=b+h+.015;});if(p){selectedTrack=p.track;renderDetail();}};

function renderDetail(){
  if(!dialog.open)return;
  const f=feeds.get(selectedCamera),t=detailVideo.currentTime;
  const points=detailVideo.readyState>=2&&!detailVideo.seeking?Monitoring.currentPoints(f.clip,t):[];
  $('detail-seek').max=finite(f.video.duration)?Math.max(0,f.video.duration-.1):29.5;
  $('detail-seek').value=f.video.currentTime;$('detail-clock').textContent=`${fmt(t)} s`;
  if(!points.some(p=>p.track===selectedTrack))selectedTrack=points[0]?.track||null;
  const picker=$('track-picker');
  const signature=points.map(p=>p.track).join('|');
  if(picker.dataset.signature!==signature){
    picker.dataset.signature=signature;picker.replaceChildren();
    for(const p of points){const b=document.createElement('button');b.className='track-chip';b.dataset.track=p.track;b.style.setProperty('--track-color',trackColor[p.track]);b.textContent=`${p.label} · ${p.track.split('-').pop()}`;b.onclick=()=>{selectedTrack=p.track;renderDetail();};picker.append(b);}
  }
  for(const b of picker.children)b.classList.toggle('active',b.dataset.track===selectedTrack);
  const active=points.find(p=>p.track===selectedTrack);
  $('forecast-info').innerHTML=active?`<p class="muted">${esc(active.label)} · estimated ${fmt(active.R)} m from camera</p>`+forecastCard(active,Number(horizonSelect.value),t):'<p class="muted">No recent animal observation at this point in the recording.</p>';
  renderTerrain(active);
}

const dismissed=new Set();
function renderAlerts(snapshots){
  activeAlerts=Monitoring.alerts(snapshots,Number($('threshold').value),activeAlerts);
  const sorted=[...activeAlerts.values()].sort((a,b)=>a.point.R-b.point.R);
  // One warning per camera (closest animal first). Warnings only exist while an animal is too close.
  const byCamera=new Map();
  for(const a of sorted){if(!byCamera.has(a.camera))byCamera.set(a.camera,[]);byCamera.get(a.camera).push(a);}
  for(const camera of [...dismissed])if(!byCamera.has(camera))dismissed.delete(camera);
  for(const [camera,node] of alertNodes)if(!byCamera.has(camera)||dismissed.has(camera)){
    alertNodes.delete(camera);node.classList.add('leaving');setTimeout(()=>node.remove(),250);
  }
  for(const [camera,group] of byCamera){
    if(dismissed.has(camera))continue;
    const closest=group[0];
    let node=alertNodes.get(camera);
    if(!node){
      node=document.createElement('div');node.className='toast';node.setAttribute('role','alert');
      node.innerHTML='<span class="toast-icon" aria-hidden="true">!</span><button class="toast-body"></button><button class="toast-close" aria-label="Dismiss warning">✕</button>';
      node.querySelector('.toast-close').onclick=()=>{dismissed.add(camera);renderAlerts(lastSnapshots);};
      alertNodes.set(camera,node);$('toasts').append(node);
    }
    node.querySelector('.toast-body').onclick=()=>openCamera(camera,closest.point.track);
    const labels=[...new Set(group.map(a=>a.point.label||'animal'))];
    const what=group.length>1?`${group.length} ${labels.length===1?labels[0]:'animals'}`:labels[0];
    const html=`<b>${esc(what[0].toUpperCase()+what.slice(1))} getting close at camera ${camera}</b><span>${group.length>1?'Closest':'Estimated'} ${fmt(closest.point.R)} m from the camera${finite(closest.point.sig_rad)?` (±${fmt(closest.point.sig_rad)} m)`:''} · click to open</span>`;
    const body=node.querySelector('.toast-body');if(body.innerHTML!==html)body.innerHTML=html;
  }
  const keys=[...byCamera.keys()].sort().join('|');
  if(keys!==lastAlertKeys){
    $('alert-live').textContent=byCamera.size?[...byCamera].map(([c,g])=>`Warning: ${g.length} animal${g.length>1?'s':''} close to camera ${c}, closest ${fmt(g[0].point.R)} meters`).join('. '):'';
    lastAlertKeys=keys;
  }
  for(const f of feeds.values()){const warn=byCamera.has(f.camera);f.card.classList.toggle('warning',warn);f.alert.hidden=!warn;cameraPins.get(f.camera)?.getElement()?.classList.toggle('warning',warn);}
}
let lastSnapshots=[];
function renderCounter(snapshots){
  // Species and group overview: same-species animals within 25 m of each other count as one group.
  const rows=snapshots.filter(s=>s.available).map(s=>({camera:s.camera,groups:Monitoring.groups(Monitoring.currentPoints(s.clip,s.time))}));
  const total=rows.reduce((n,r)=>n+r.groups.reduce((m,g)=>m+g.count,0),0);
  $('animal-total').textContent=total;
  const describe=(g,name)=>g.count>1?`group of ${g.count} ${Insights.plural(g.count,name(g.label))}`:`1 ${name(g.label)}`;
  const html=rows.map(({camera,groups})=>{
    if(!groups.length)return `<span class="cam-chip" title="Camera ${camera}: no animal in view">${camera.slice(-3)} · 0</span>`;
    const text=groups.map(g=>describe(g,l=>l)).join(', '),short=groups.map(g=>describe(g,Insights.shortLabel)).join(' + ');
    const closest=Math.min(...groups.map(g=>g.closest??Infinity));
    return `<button class="cam-chip has" data-camera="${camera}" title="Camera ${camera}: ${esc(text)}${finite(closest)?`, closest ${fmt(closest)} m from the camera`:''} · click to open">${camera.slice(-3)} · ${esc(short)}</button>`;
  }).join('');
  if($('animal-breakdown').innerHTML!==html)$('animal-breakdown').innerHTML=html;
  document.querySelector('.animal-counter').classList.toggle('empty',!total);
}
$('animal-breakdown').onclick=e=>{const b=e.target.closest('button[data-camera]');if(b)openCamera(b.dataset.camera);};
$('arrow-mode').onchange=()=>{Monitoring.arrowMode=$('arrow-mode').value;};
$('threshold').onchange=()=>{const n=Number($('threshold').value);$('threshold').value=finite(n)&&n>=1?Math.min(200,n):7;activeAlerts.clear();dismissed.clear();};
$('terrain-toggle').onchange=()=>{
  terrainLayer.clearLayers();if(!$('terrain-toggle').checked)return;
  for(const c of Object.values(DATA.cameras))for(const cell of c.terrain_cells||[])L.polygon(cell.polygon,{color:'#c6ecab',weight:.4,fillColor:cell.z>=0?'#d7ce80':'#579f7b',fillOpacity:.25}).bindTooltip(`Terrain ${fmt(cell.z)} m relative to camera ground · 25 m grid`).addTo(terrainLayer);
};
function renderMap(snapshots){
  animalLayer.clearLayers();let count=0;
  for(const s of snapshots){
    if(!s.available)continue;
    const points=Monitoring.displayPoints(s.clip,s.time);count+=points.length;
    if($('trail').checked){
      for(const p of points){const history=s.clip.points.filter(q=>q.track===p.track&&q.animal&&q.t<=s.time&&q.t>=s.time-6&&validPosition(q)).map(q=>[q.lat,q.lon]);if(validPosition(p))history.push([p.lat,p.lon]);if(history.length>1)L.polyline(history,{color:trackColor[p.track],weight:2,opacity:.6,interactive:false}).addTo(animalLayer);}
    }
    for(const p of points){
      if(!validPosition(p))continue;
      if(forecastBox.checked)drawForecast(p,Number(horizonSelect.value),s.time,animalLayer);
      L.circleMarker([p.lat,p.lon],{radius:6,color:'#091b12',weight:2,opacity:p.opacity,fillColor:trackColor[p.track],fillOpacity:p.opacity}).bindTooltip(`${esc(p.label)} · camera ${s.camera}<br>Estimated ${fmt(p.R)} m · click to inspect`).on('click',()=>openCamera(s.camera,p.track)).addTo(animalLayer);
    }
  }
  $('map-summary').textContent=`${snapshots.filter(s=>s.available).length} / ${feeds.size} camera views ready · ${count} recent animal observations · ${playing?'Replay running':'Replay paused'}`;
}
const clearCanvas=cv=>cv.getContext('2d').clearRect(0,0,cv.width,cv.height);
// Overlays follow the video every animation frame. While a video is seeking the last drawing is kept, so boxes do not blink.
function drawOverlays(){
  for(const f of feeds.values()){
    if(f.failed){clearCanvas(f.canvas);continue;}
    if(f.video.readyState>=2&&!f.video.seeking)drawCamera(f.canvas,f.clip,f.video.currentTime,true);
  }
  if(!dialog.open)return;
  const f=feeds.get(selectedCamera);
  if(detailVideo.readyState<2||detailVideo.seeking)return;
  drawCamera($('detail-canvas'),f.clip,detailVideo.currentTime);
  // Keep the enlarged video in step with its feed by nudging playback speed; only seek on large drift.
  const drift=f.video.currentTime-detailVideo.currentTime,speed=Number($('speed').value);
  if(Math.abs(drift)>1.5&&!f.video.seeking)detailVideo.currentTime=f.video.currentTime;
  else detailVideo.playbackRate=Math.abs(drift)>.05?speed*(1+Math.max(-.15,Math.min(.15,drift*.5))):speed;
}
function tick(now){
  drawOverlays();
  if(now-lastRender>150){
    lastRender=now;const snapshots=[];
    for(const f of feeds.values()){
      const t=f.video.currentTime,available=f.video.readyState>=2&&!f.video.seeking&&!f.failed;
      if(t<f.lastTime-.1)for(const [key,a] of activeAlerts)if(a.camera===f.camera)activeAlerts.delete(key);
      f.lastTime=t;snapshots.push({camera:f.camera,clip:f.clip,time:t,available});
      f.count.textContent=available||f.video.seeking?`${Monitoring.currentPoints(f.clip,t).length} animals detected`:f.failed?'Recording unavailable':'Loading recording…';f.clock.textContent=`${fmt(t)} s`;
    }
    if(dialog.open)renderDetail();
    lastSnapshots=snapshots;renderAlerts(snapshots);renderCounter(snapshots);renderMap(snapshots);Insights.update(snapshots,activeAlerts);
  }
  requestAnimationFrame(tick);
}
new ResizeObserver(()=>map.invalidateSize()).observe($('map'));
// Deep link (Sahib): viewer.html#<clip id>@<seconds>, e.g. #1b9933d6@12 opens that recording at that time.
function openDeepLink(){
  const [id,at]=decodeURIComponent(location.hash.slice(1)).split('@'),clip=DATA.clips.find(c=>c.id===id);
  if(!clip)return;
  $('mode').value=clip.period;configureFeeds(CameraSelection.context(clip),clip);
  const time=Number(at);if(finite(time)&&time>=0)seekAll(time);
  openCamera(clip.cam);
}
window.addEventListener('hashchange',openDeepLink);
openDeepLink();
// Start only after every script (insights.js too) has run; scripts can still be downloading here.
if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',()=>requestAnimationFrame(tick));else requestAnimationFrame(tick);
