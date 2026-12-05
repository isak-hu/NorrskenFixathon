const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const root = path.resolve(__dirname, '..');
const context = vm.createContext({});
vm.runInContext(fs.readFileSync(path.join(root, 'viewer/camera_selection.js'), 'utf8'), context);
vm.runInContext(fs.readFileSync(path.join(root, 'viewer/data.js'), 'utf8'), context);
const selector = context.CameraSelection;
const clips = vm.runInContext('DATA.clips', context);
const byId = id => clips.find(c => c.id === id);
const morning = selector.context(byId('01f642f3'));
assert.equal(selector.choose(clips, '000067', morning).clip.id, '2d2962bb');
assert.equal(selector.choose(clips, '000068', morning).clip.id, 'f4266a01');
const afternoon = selector.context(byId('2ac6d215'));
assert.equal(selector.choose(clips, '000067', afternoon).clip.id, '7bd43634');
// Lack of afternoon footage must prefer a daylight morning over nighttime.
assert.equal(selector.choose(clips, '000013', afternoon).clip.lighting, 'day');
const night = selector.context(byId('ca0f739f'));
assert.equal(selector.choose(clips, '000067', night).clip.lighting, 'night');
assert.equal(selector.choose(clips, '000068', night).matchedLighting, false);
assert.equal(selector.choose(clips, '000013', night).clip.lighting, 'night');
assert.equal(selector.choose(clips, 'missing', night), null);
const counts = {};
for (const c of clips) counts[c.cam] = (counts[c.cam] || 0) + Number(c.lighting === 'night');
assert.deepEqual(counts, {'000013':4, '000067':4, '000068':0});
// Circular clock distance selects 23:50 over 02:00 for a 00:10 source.
assert.equal(selector.choose([
  {id:'late',cam:'x',lighting:'night',period:'night',local_minute:1430},
  {id:'early',cam:'x',lighting:'night',period:'night',local_minute:120}
], 'x', {lighting:'night',period:'night',minute:10}).clip.id, 'late');
console.log('Camera selection: morning, afternoon, night, fallback, missing camera and midnight checks passed.');
