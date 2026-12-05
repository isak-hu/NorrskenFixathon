/* Replay selection is independent of the computer's current date/time. */
globalThis.CameraSelection = {
  context(clip) {
    return {lighting:clip.lighting, period:clip.period, minute:clip.local_minute};
  },
  choose(clips, camera, context) {
    const candidates=clips.map((clip,index)=>({clip,index})).filter(c=>c.clip.cam===camera);
    if(!candidates.length)return null;
    const difference=c=>{const d=Math.abs(c.clip.local_minute-context.minute);return Math.min(d,1440-d);};
    candidates.sort((a,b)=>
      Number(b.clip.lighting===context.lighting)-Number(a.clip.lighting===context.lighting)||
      Number(b.clip.period===context.period)-Number(a.clip.period===context.period)||
      difference(a)-difference(b)||a.clip.id.localeCompare(b.clip.id));
    const selected=candidates[0];
    return {...selected,matchedLighting:selected.clip.lighting===context.lighting};
  }
};
