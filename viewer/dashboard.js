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
const map=L.map('map',{maxZoom:22,minZoom:12,zoomControl:false});
const NATIVE=18,MAXZ=22;  // Esri has no z19 imagery at Sättra: scale up z18 tiles instead of showing 'Map data not yet available'
// Cached satellite patches sit below the online tiles: they only show when tiles are unavailable (offline demo).
map.createPane('offline').style.zIndex=150;
map.createPane('labels').style.zIndex=320;map.getPane('labels').style.pointerEvents='none';
const esri='https://server.arcgisonline.com/ArcGIS/rest/services/';
const basemaps={
  satellite:L.layerGroup([
    L.tileLayer(esri+'World_Imagery/MapServer/tile/{z}/{y}/{x}',{maxNativeZoom:NATIVE,maxZoom:MAXZ,attribution:'Imagery © Esri, Maxar, Earthstar Geographics'}),
    L.tileLayer(esri+'Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}',{maxNativeZoom:NATIVE,maxZoom:MAXZ,pane:'labels'}),
  ]),
  map:L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',{maxNativeZoom:19,maxZoom:MAXZ,attribution:'© OpenStreetMap contributors'}),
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
  cameraPins.set(id,L.marker([c.lat,c.lon],{icon:L.divIcon({className:'camera-pin',iconSize:[18,18],iconAnchor:[9,9],html:`<i></i><span>Camera ${id}</span>`}),title:`Open camera ${id}`,keyboard:true,zIndexOffset:1500}).on('click',()=>openCamera(id)).addTo(map));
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
// Camera dialog: satellite mini-map of the selected camera, synced with its video.
const detailMap=L.map('detail-map',{maxZoom:MAXZ,zoomControl:true,attributionControl:false});
L.tileLayer(esri+'World_Imagery/MapServer/tile/{z}/{y}/{x}',{maxNativeZoom:NATIVE,maxZoom:MAXZ}).addTo(detailMap);
for(const [id,c] of Object.entries(DATA.cameras)){
  const range=id==='000068'?150:40;
  L.polygon([[c.lat,c.lon],...Array.from({length:23},(_,i)=>move(c.lat,c.lon,c.heading-55+i*5,range))],{color:'#9ddab9',weight:1,fillOpacity:.06,interactive:false}).addTo(detailMap);
  L.circleMarker([c.lat,c.lon],{radius:5,color:'#081514',weight:2,fillColor:'#c9ffe3',fillOpacity:1,interactive:false}).addTo(detailMap);
}
const detailLayer=L.layerGroup().addTo(detailMap);
function fitDetailMap(){
  const c=DATA.cameras[selectedCamera],pts=feeds.get(selectedCamera).clip.points.filter(p=>p.animal&&validPosition(p)).map(p=>[p.lat,p.lon]);
  detailMap.invalidateSize();detailMap.fitBounds([[c.lat,c.lon],...pts],{padding:[25,25],maxZoom:21});
}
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
  if(changed){loadDetail();fitDetailMap();}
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
  if(detailVideo.readyState>=2&&!detailVideo.seeking)drawCamera($('detail-canvas'),f.clip,t);
  else $('detail-canvas').getContext('2d').clearRect(0,0,$('detail-canvas').width,$('detail-canvas').height);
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
  $('behaviour-strip-wrap').hidden=!selectedTrack||!behaviourOn();
  if(selectedTrack&&behaviourOn()){drawBehaviourStrip($('behaviour-strip'),f.clip,selectedTrack,t);$('strip-track').textContent=`Behaviour over time · track ${selectedTrack.split('-').pop()}`;}
  $('forecast-info').innerHTML=points.length?points.map(p=>animalLine(p,p.track===selectedTrack)).join(''):'<p class="muted">No animal in view right now.</p>';
  detailLayer.clearLayers();
  for(const p of points){
    if(!validPosition(p))continue;
    const hist=f.clip.points.filter(q=>q.track===p.track&&q.animal&&q.t<=t&&q.t>=t-10&&validPosition(q));
    if(hist.length>1)L.polyline(hist.map(q=>[q.lat,q.lon]),{color:trackColor[p.track],weight:2,opacity:.7,interactive:false}).addTo(detailLayer);
    if(forecastBox.checked)drawForecast(p,Number(horizonSelect.value),t,detailLayer);
    drawBehaviour(p,detailLayer);
    L.circleMarker([p.lat,p.lon],{radius:p.track===selectedTrack?7:5,color:'#091b12',weight:2,fillColor:trackColor[p.track],fillOpacity:1}).bindTooltip(`${esc(p.label)} · ${fmt(p.R)} m`).on('click',()=>{selectedTrack=p.track;renderDetail();}).addTo(detailLayer);
  }
  // terrain panel only where there is real terrain data (field camera: EU-DEM + Lantmäteriet tree line)
  document.querySelector('.terrain-panel').hidden=!active?.terrain;
  if(active?.terrain)renderTerrain(active);
}

function renderAlerts(snapshots){
  activeAlerts=Monitoring.alerts(snapshots,Number($('threshold').value),activeAlerts);
  const sorted=[...activeAlerts.values()].sort((a,b)=>a.point.R-b.point.R);
  // One warning per camera (closest animal first), as in the dashboard sketch.
  const byCamera=new Map();
  for(const a of sorted){if(!byCamera.has(a.camera))byCamera.set(a.camera,[]);byCamera.get(a.camera).push(a);}
  for(const [camera,node] of alertNodes)if(!byCamera.has(camera)){node.remove();alertNodes.delete(camera);}
  for(const [camera,group] of byCamera){
    const closest=group[0];
    let node=alertNodes.get(camera);
    if(!node){node=document.createElement('button');node.className='alert-button';alertNodes.set(camera,node);$('alerts-list').append(node);}
    node.onclick=()=>openCamera(camera,closest.point.track);
    const labels=[...new Set(group.map(a=>a.point.label||'animal'))];
    const what=group.length>1?`${group.length} ${labels.length===1?labels[0]:'animals'}`:labels[0];
    const title=what[0].toUpperCase()+what.slice(1);
    const html=`<b>${esc(title)} getting close at camera ${camera}</b><span>${group.length>1?'Closest':'Estimated'} ${fmt(closest.point.R)} m from camera${finite(closest.point.sig_rad)?` · ±${fmt(closest.point.sig_rad)} m`:''}</span><small>Click to open camera view ↗</small>`;
    if(node.innerHTML!==html)node.innerHTML=html;
  }
  const keys=[...byCamera.keys()].sort().join('|');
  if(keys!==lastAlertKeys){
    $('alert-live').textContent=byCamera.size?[...byCamera].map(([c,g])=>`Animal getting close at camera ${c}, estimated ${fmt(g[0].point.R)} meters`).join('. '):'No active proximity warnings.';
    // Re-trigger the attention animation only when a camera gets a new warning.
    if([...byCamera.keys()].some(c=>!lastAlertKeys.split('|').includes(c))){const panel=document.querySelector('.alerts-panel');panel.classList.remove('flash');void panel.offsetWidth;panel.classList.add('flash');}
    lastAlertKeys=keys;
  }
  $('alert-count').textContent=sorted.length;$('alert-count').title=`${sorted.length} animal(s) inside the warning distance`;$('alerts-empty').hidden=!!sorted.length;
  $('alerts-title').textContent=byCamera.size?`Animal${sorted.length>1?'s':''} close to ${byCamera.size>1?`${byCamera.size} cameras`:'a camera'}`:'Proximity watch';
  document.querySelector('.alerts-panel').classList.toggle('active',!!sorted.length);
  for(const f of feeds.values()){const warn=byCamera.has(f.camera);f.card.classList.toggle('warning',warn);f.alert.hidden=!warn;cameraPins.get(f.camera)?.getElement()?.classList.toggle('warning',warn);}
}
$('threshold').onchange=()=>{const n=Number($('threshold').value);$('threshold').value=finite(n)&&n>=1?Math.min(200,n):7;$('threshold-echo').textContent=$('threshold').value;activeAlerts.clear();};
$('terrain-toggle').onchange=()=>{
  terrainLayer.clearLayers();if(!$('terrain-toggle').checked)return;
  for(const c of Object.values(DATA.cameras))for(const cell of c.terrain_cells||[])L.polygon(cell.polygon,{color:'#c6ecab',weight:.4,fillColor:cell.z>=0?'#d7ce80':'#579f7b',fillOpacity:.25}).bindTooltip(`Terrain ${fmt(cell.z)} m relative to camera ground · 25 m grid`).addTo(terrainLayer);
};
function renderMap(snapshots){
  animalLayer.clearLayers();let count=0;
  for(const s of snapshots){
    if(!s.available)continue;
    const points=Monitoring.currentPoints(s.clip,s.time);count+=points.length;
    if($('trail').checked){
      for(const p of points){const history=s.clip.points.filter(q=>q.track===p.track&&q.animal&&q.t<=s.time&&q.t>=s.time-6&&validPosition(q));if(history.length>1)L.polyline(history.map(q=>[q.lat,q.lon]),{color:trackColor[p.track],weight:2,opacity:.6,interactive:false}).addTo(animalLayer);}
    }
    for(const p of points){
      if(!validPosition(p))continue;
      if(forecastBox.checked)drawForecast(p,Number(horizonSelect.value),s.time,animalLayer);
      drawBehaviour(p,animalLayer);
      L.circleMarker([p.lat,p.lon],{radius:6,color:'#091b12',weight:2,fillColor:trackColor[p.track],fillOpacity:1}).bindTooltip(`${esc(p.label)} · camera ${s.camera}<br>Estimated ${fmt(p.R)} m · click to inspect`).on('click',()=>openCamera(s.camera,p.track)).addTo(animalLayer);
    }
  }
  $('map-summary').textContent=`${snapshots.filter(s=>s.available).length} / ${feeds.size} camera views ready · ${count} recent animal observations · ${playing?'Replay running':'Replay paused'}`;
}
function tick(now){
  if(now-lastRender>150){
    lastRender=now;const snapshots=[];
    for(const f of feeds.values()){
      const t=f.video.currentTime,available=f.video.readyState>=2&&!f.video.seeking&&!f.failed;
      if(t<f.lastTime-.1)for(const [key,a] of activeAlerts)if(a.camera===f.camera)activeAlerts.delete(key);
      f.lastTime=t;snapshots.push({camera:f.camera,clip:f.clip,time:t,available});
      if(available)drawCamera(f.canvas,f.clip,t,true);else f.canvas.getContext('2d').clearRect(0,0,f.canvas.width,f.canvas.height);
      f.count.textContent=available?`${Monitoring.currentPoints(f.clip,t).length} animals detected`:f.failed?'Recording unavailable':'Loading recording…';f.clock.textContent=`${fmt(t)} s`;
    }
    if(dialog.open){const f=feeds.get(selectedCamera);if(detailVideo.readyState>=2&&!detailVideo.seeking&&Math.abs(detailVideo.currentTime-f.video.currentTime)>.35)detailVideo.currentTime=f.video.currentTime;renderDetail();}
    renderAlerts(snapshots);renderMap(snapshots);
  }
  requestAnimationFrame(tick);
}
new ResizeObserver(()=>map.invalidateSize()).observe($('map'));
requestAnimationFrame(tick);
