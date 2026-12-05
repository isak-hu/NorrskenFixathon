const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const context = vm.createContext({});
vm.runInContext(fs.readFileSync(path.join(__dirname, '..', 'viewer/monitor.js'), 'utf8'), context);
const M = context.Monitoring;
const moving = (h, dir) => ({status: 'moving', heading_deg: h, camera_direction: dir, display_heading_deg: h, display_kind: 'confirmed', display_camera_direction: dir});
const clip = {points: [
  {t: 0, track: 'a', animal: true, bbox: [0.1, 0.2, 0.1, 0.1], lat: 59, lon: 17, R: 10, prediction: moving(350, [1, 0])},
  {t: 1, track: 'a', animal: true, bbox: [0.3, 0.2, 0.1, 0.1], lat: 59.001, lon: 17, R: 6, prediction: moving(10, [0, 1])},
  {t: 0.5, track: 'x', animal: false, bbox: [0, 0, 1, 1]},
]};
// Halfway between detections the box, position and directions are interpolated.
const [mid] = M.displayPoints(clip, 0.5);
assert.ok(Math.abs(mid.bbox[0] - 0.2) < 1e-9);
assert.ok(Math.abs(mid.lat - 59.0005) < 1e-9);
assert.ok(Math.abs(mid.heading - 360) < 1e-9, 'heading turns the short way across north');
assert.ok(Math.abs(mid.imageAngle - 45) < 1e-9);
assert.equal(mid.opacity, 1);
// Values used for alerts stay those of the latest observation, not the future one.
assert.equal(mid.R, 10);
assert.equal(M.currentPoints(clip, 0.5)[0].bbox[0], 0.1);
// After the last detection the box stays put and fades out, then disappears after 2 s.
const [late] = M.displayPoints(clip, 2.5);
assert.equal(late.bbox[0], 0.3);
assert.ok(late.opacity < 1 && late.opacity >= 0.2);
assert.equal(M.displayPoints(clip, 3.1).length, 0);
// Non-animal detections are never shown.
assert.ok(M.displayPoints(clip, 0.6).every(p => p.animal));
// Arrows fade in when a direction starts.
const still = {status: 'stationary'};
const arrows = {points: [
  {t: 0, track: 'b', animal: true, bbox: [0, 0, .1, .1], prediction: still},
  {t: 1, track: 'b', animal: true, bbox: [0, 0, .1, .1], prediction: moving(90, [1, 0])},
  {t: 2, track: 'b', animal: true, bbox: [0, 0, .1, .1], prediction: moving(90, [1, 0])},
  {t: 3, track: 'b', animal: true, bbox: [0, 0, .1, .1], prediction: still},
]};
const at = time => M.displayPoints(arrows, time)[0];
assert.ok(at(0.5).arrowAlpha === 0 && at(0.5).arrowPrediction === null);
assert.ok(at(1.05).arrowAlpha > 0 && at(1.05).arrowAlpha < 1, 'fades in');
assert.equal(at(2.2).arrowAlpha, 1);
// Without a shown direction from the model (display_heading_deg), a stopped animal shows no arrow.
assert.equal(at(3.4).arrowAlpha, 0);
assert.equal(at(3.4).arrowPrediction, null);
console.log('Monitor display smoothing checks passed.');

// Same-species animals close together form one group; far away or other species do not.
const animalAt = (track, label, dE, R = 20) => ({track, label, lat: 59 + dE / 111320, lon: 17, R});
const groups = M.groups([animalAt('1', 'roe deer', 0, 30), animalAt('2', 'roe deer', 10, 25), animalAt('3', 'roe deer', 18, 40), animalAt('4', 'roe deer', 80), animalAt('5', 'fox', 5)]);
assert.equal(JSON.stringify(groups.map(g => [g.label, g.count])), JSON.stringify([['roe deer', 3], ['fox', 1], ['roe deer', 1]]));
assert.equal(groups[0].closest, 25);
console.log('group overview ok');

// A direction, once shown, is held (dimmed) while the animal pauses, and only ends with the track.
const heldClip = {points: [
  {t: 0, track: 'h', animal: true, bbox: [0.1, 0.2, 0.1, 0.1], lat: 59, lon: 17, R: 10, prediction: moving(90, [1, 0])},
  {t: 1, track: 'h', animal: true, bbox: [0.1, 0.2, 0.1, 0.1], lat: 59, lon: 17, R: 10,
   prediction: {status: 'stationary', display_heading_deg: 90, display_kind: 'held', display_camera_direction: [1, 0]}},
  {t: 2, track: 'h', animal: true, bbox: [0.1, 0.2, 0.1, 0.1], lat: 59, lon: 17, R: 10,
   prediction: {status: 'uncertain', display_heading_deg: 90, display_kind: 'held', display_camera_direction: [1, 0]}},
]};
for (const time of [0.6, 1.0, 1.5, 2.0, 2.9]) {
  const [h] = M.displayPoints(heldClip, time);
  assert.equal(h.arrowAlpha, 1, `arrow stays visible at ${time}s`);
  assert.equal(h.heading, 90);
}
assert.equal(M.displayPoints(heldClip, 1.2)[0].held, true);
assert.equal(M.displayPoints(heldClip, 4.5).length, 0, 'gone once the animal has left the view');
console.log('held direction ok');

// "Confirmed only" hides the weaker tiers.
M.arrowMode = 'confirmed';
assert.equal(M.displayPoints(heldClip, 1.2)[0].arrowAlpha, 0);
assert.equal(M.displayPoints(heldClip, 0.5)[0].arrowAlpha, 1);
M.arrowMode = 'all';
console.log('arrow mode ok');
