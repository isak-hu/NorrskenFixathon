/* Pure replay/alert logic. Distances are estimates relative to each camera. */
globalThis.Monitoring = {
  arrowMode:'all',  // 'all' or 'confirmed'
  currentPoints(clip, time) {
    const latest=new Map();
    for(const p of clip.points){
      if(!p.animal||!p.track||p.t>time+1e-7)continue;
      if(!latest.has(p.track)||latest.get(p.track).t<p.t)latest.set(p.track,p);
    }
    return [...latest.values()].filter(p=>time-p.t<=2);
  },
  _tracks:new WeakMap(),
  tracks(clip) {
    let byTrack=this._tracks.get(clip);
    if(!byTrack){
      byTrack=new Map();
      for(const p of clip.points){if(!p.animal||!p.track)continue;if(!byTrack.has(p.track))byTrack.set(p.track,[]);byTrack.get(p.track).push(p);}
      for(const list of byTrack.values())list.sort((a,b)=>a.t-b.t);
      this._tracks.set(clip,byTrack);
    }
    return byTrack;
  },
  /* Display-only smoothing for recorded replay. Detections exist every ~1-1.5 s, so boxes,
     map dots and arrow directions are interpolated towards the track's next detection to follow
     the video. Alerts and forecasts still use only the latest observation (currentPoints). */
  displayPoints(clip, time, maxGap=2.5) {
    const lerp=(a,b,k)=>a+(b-a)*k, finite=Number.isFinite;
    const turn=(a,b,k)=>a+((((b-a)%360)+540)%360-180)*k;
    return this.currentPoints(clip,time).map(p=>{
      const list=this.tracks(clip).get(p.track),index=list.indexOf(p),next=list[index+1],prev=list[index-1];
      const linked=!!next&&next.t-p.t<=maxGap;
      const k=linked?Math.min(1,Math.max(0,(time-p.t)/(next.t-p.t))):0;
      const d={...p,observed:p,progress:k};
      d.bbox=p.bbox.map((v,i)=>lerp(v,next?.bbox?.[i]??v,k));
      if(k&&[p.lat,p.lon,next.lat,next.lon].every(finite)){d.lat=lerp(p.lat,next.lat,k);d.lon=lerp(p.lon,next.lon,k);}
      const f=p.prediction,g=next?.prediction,moving=q=>q?.status==='moving'&&finite(q.heading_deg);
      // Shown direction (model tiers: confirmed > likely > trend > held). Once a track has a direction the
      // arrow stays until the animal leaves the view. arrowMode 'confirmed' shows only confirmed arrows.
      const allowed=q=>finite(q?.display_heading_deg)&&(this.arrowMode!=='confirmed'||q.display_kind==='confirmed');
      const shown=q=>allowed(q)?q.display_heading_deg:null;
      const vector=q=>allowed(q)?q.display_camera_direction:null;
      const dir=q=>{const v=vector(q);return Array.isArray(v)&&v.every(finite)?Math.atan2(v[1],v[0])*180/Math.PI:null;};
      const h0=shown(f),h1=linked?shown(g):null;
      d.heading=h0===null?null:h1===null?h0:turn(h0,h1,k);
      const a=dir(f),b=linked?dir(g):null;
      d.imageAngle=a===null?null:b===null?a:turn(a,b,k);
      d.arrowKind=allowed(f)?f.display_kind:null;d.held=d.arrowKind==='held';
      d.arrowPrediction=!d.arrowKind?null:d.arrowKind==='confirmed'&&moving(f)?f:{...f,status:d.arrowKind,heading_deg:f.display_heading_deg,heading_sd_deg:f.display_sd_deg,camera_direction:f.display_camera_direction};
      // Fade in only when a direction first appears; afterwards it never blinks off within the track.
      const age=time-p.t,hadArrow=!!prev&&p.t-prev.t<=maxGap&&allowed(prev.prediction);
      d.arrowAlpha=d.arrowPrediction?(hadArrow?1:Math.min(1,.15+age/.5)):0;
      // Forecast path as offsets from the forecast origin, interpolated towards the next forecast,
      // so the drawn path moves with the animal instead of jumping at every detection.
      const offsets=q=>moving(q)&&finite(q.origin_lat)&&finite(q.origin_lon)&&q.points?.length?q.points.map(pt=>({h:pt.horizon_s,
        dlat:pt.lat-q.origin_lat,dlon:pt.lon-q.origin_lon,major:pt.motion_sigma_major_m,minor:pt.motion_sigma_minor_m,
        bearing:pt.motion_ellipse_bearing_deg,map:pt.sigma_major_m})):null;
      const A=offsets(f),Bn=linked?offsets(g):null;
      d.forecast=A&&A.map(x=>{const y=Bn?.find(z=>z.h===x.h);if(!y)return x;
        return {h:x.h,dlat:lerp(x.dlat,y.dlat,k),dlon:lerp(x.dlon,y.dlon,k),major:lerp(x.major,y.major,k),minor:lerp(x.minor,y.minor,k),
          bearing:x.bearing+((((y.bearing-x.bearing)%180)+270)%180-90)*k,map:lerp(x.map,y.map,k)};});
      d.forecastContinuous=!!(A&&Bn);
      // Fade out a track whose next detection is missing instead of letting it pop.
      d.opacity=linked?1:Math.max(.2,1-Math.max(0,time-p.t-1)/1);
      return d;
    });
  },
  alerts(feeds, threshold, previous=new Map()) {
    const next=new Map();
    for(const feed of feeds){
      if(!feed.available)continue;
      for(const point of this.currentPoints(feed.clip,feed.time)){
        if(!Number.isFinite(point.R)||point.R<0)continue;
        const key=`${feed.camera}/${feed.clip.id}/${point.track}`;
        const limit=previous.has(key)?threshold+2:threshold;
        if(point.R<=limit)next.set(key,{key,camera:feed.camera,clip:feed.clip.id,point,time:feed.time});
      }
    }
    return next;
  },
  /* Species/group overview for one camera: animals of the same label within `radius` metres
     of each other (single linkage on estimated positions) form a group. */
  groups(points, radius=25) {
    const metres=(a,b)=>Math.hypot((a.lat-b.lat)*111320,(a.lon-b.lon)*111320*Math.cos(a.lat*Math.PI/180));
    const located=p=>Number.isFinite(p.lat)&&Number.isFinite(p.lon);
    const seen=new Set(),out=[];
    for(const p of points){
      if(seen.has(p))continue;
      const members=[p];seen.add(p);
      for(let i=0;i<members.length;i++)for(const q of points){
        if(seen.has(q)||(q.label||'animal')!==(p.label||'animal'))continue;
        if(located(members[i])&&located(q)&&metres(members[i],q)<=radius){members.push(q);seen.add(q);}
      }
      const ranges=members.map(m=>m.R).filter(Number.isFinite);
      out.push({label:p.label||'animal',count:members.length,tracks:members.map(m=>m.track),closest:ranges.length?Math.min(...ranges):null});
    }
    return out.sort((a,b)=>b.count-a.count||a.label.localeCompare(b.label));
  }
};
