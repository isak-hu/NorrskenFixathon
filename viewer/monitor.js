/* Pure replay/alert logic. Distances are estimates relative to each camera. */
globalThis.Monitoring = {
  currentPoints(clip, time) {
    const latest=new Map();
    for(const p of clip.points){
      if(!p.animal||!p.track||p.t>time+1e-7)continue;
      if(!latest.has(p.track)||latest.get(p.track).t<p.t)latest.set(p.track,p);
    }
    return [...latest.values()].filter(p=>time-p.t<=2);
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
  }
};
