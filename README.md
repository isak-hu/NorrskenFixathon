# Pixel → GPS for trail-camera animals (Flox Challenge A)

This prototype estimates where a detected animal is on the map: its distance, compass bearing, latitude and longitude, and its heading when it moves. It uses only the camera's position and heading, the fisheye image, and **the animal itself as a ruler**. The ruler size comes from the species: BioCLIP identifies the species, GBIF supplies its body size, and the size calibrates the camera.

## Pipeline

| Step | What it does | Data source |
|---|---|---|
| 1. Lens | Equidistant fisheye model, r = f·θ. The 110° FOV spans the image circle, and the circle is found automatically from the dark border. | Video frames |
| 2. Species | BioCLIP 2 zero-shot classification of every detection crop. Prompts are built from the GBIF backbone taxonomy. | `imageomics/bioclip-2`, GBIF API |
| 3. Size prior | Shoulder height is parsed from GBIF "Descriptive notes", e.g. roe deer 65–84 cm. The prior is weighted by the species probabilities. | GBIF species descriptions (Handbook of the Mammals of the World text) |
| 4. Camera pose | **Self-calibration from the animals.** An animal of height H at range R must satisfy H/R = tan(e_top) − tan(e_feet), and its feet must lie on the ground. Fitting all detections gives camera height and pitch. The field camera's pitch also comes from the field-edge horizon. | Detections + step 3 |
| 5. Terrain (field camera) | Rays are cast onto EU-DEM 25 m terrain instead of a flat plane. The horizon is corrected using the OSM forest-edge distance. | OpenTopoData EU-DEM, OSM Overpass |
| 6. Position | The ground-plane range and the size-based range are fused, weighted by inverse variance. Bearing = heading + angle in the image. Each position gets a 1σ ellipse (radial and tangential). | |
| 7. Heading | Detections are tracked per clip (Hungarian matching), then a robust velocity fit runs on map positions. A heading is reported only when the movement is statistically significant (z > 3). | |

The two range cues complement each other. Close up, the ground-plane cue is precise. Far away, the feet sit almost on the horizon and the ground-plane cue breaks down, so the size cue takes over.

## Run

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python run_species.py        # BioCLIP over all crops -> data/species.json (~2 GB model download first time)
.venv/bin/python calibrate_landmarks.py  # camera heading from landmarks -> pix2gps/landmarks_<cam>.json, out/landmarks_000068.jpg
.venv/bin/python calibrate_horizon.py  # field camera horizon (+ terrain) -> pix2gps/horizon_068.json
.venv/bin/python calibrate_landmark.py # field camera: tree line from Lantmäteriet orthophoto -> data/lm/treeline_068.json, pix2gps/landmark_068.json
.venv/bin/python make_outputs.py       # out/positions.csv, positions.geojson, summary.json, map_*.png
.venv/bin/python make_video.py         # out/demo_<clip>.mp4 (camera view + live map); field clips show the green tree line
.venv/bin/python eval_map_reference.py # field camera: map-anchored vs size range, sensitivity to mount height
.venv/bin/python viewer_data.py        # viewer/data.js, then open viewer.html
```

## Results (20 clips, 534 detections)

| Camera | Pitch source | Pitch | Est. mounting height | Range of animals |
|---|---|---|---|---|
| 013 forest | animals | 15.4° ± 1.8 | 1.72 ± 0.35 m | 3–19 m |
| 067 forest | animals | 21.0° ± 1.3 | 1.77 ± 0.17 m | 3–15 m |
| 068 field | Lantmäteriet tree line + terrain | 19.6° | 1.85 ± 0.05 m | 24–70 m (median 39 m) |

(± values are bootstrap over clips.)

### Checks (there is no ground truth, so these are consistency checks, not accuracy measurements)

1. **Two independent pitch estimates agree.** For the field camera, pitch from animal sizes alone was 15.1°. Pitch from the horizon was 16.8° assuming flat ground, and about 15.6° after allowing for the field edge sitting above the true horizon. The two estimates use independent cues and agree to within about 1–2°.
2. **Terrain explains an outlier.** With flat ground the field camera came out 3.2 m high. EU-DEM shows the field drops about 1.6 m where the deer stand. Correcting for that gives 1.70 m, the same as the two forest cameras.
3. **Land-use plausibility.** 100% of field-camera positions fall in OSM farmland and 0% in buildings. 100% of camera 013 positions fall in OSM forest, and 72% of camera 067's.
4. **Heading from landmarks (applied).** See *Landmark heading calibration* below: the field camera's heading is 86.0° ± 3.3° instead of the hand-set 90°. After the correction the field camera's height comes out at 1.77 m, the same as the two forest cameras (1.72 and 1.77 m), and 100% of positions still fall in farmland.
5. **BioCLIP.** On close or daytime crops it gives roe deer at 0.90–0.98. On 20 px field crops and dark IR crops it is near-uniform. That uncertainty is carried into the size prior and labelled "species uncertain".

### Landmark heading calibration

Hand-entered camera headings are only good to about ±10°, and a heading error rotates
every position and every direction arrow on the map. `pix2gps/landmarks.py` identifies
landmarks in the field camera (000068) and matches them to OpenStreetMap:

1. A median of 18 daytime frames removes the animals and leaves a clean background.
2. A white top-hat filter finds bright, compact, low-saturation structures (houses,
   sheds, a garage) in a band around the field edge.
3. OSM buildings count as visible when they stand at most 30, 60 or 100 m behind the
   OSM forest edge (leafless trees). Each assumption is run separately.
4. Every candidate heading is scored with a robust mixture likelihood: each detection
   lies on a building's bearing interval (1° sd) or is a false alarm (60%, from birch
   trunks). This is combined with the field-edge profile fit and a 10° prior around the
   installer's value.

The result is **86.0° ± 3.3°** (installer 90°), with 7 matched buildings at 288–377 m.
The heading is applied only when the posterior sd is below 4°; otherwise the installer
value stays. `out/landmarks_000068.jpg` shows the detections (red), the matched buildings
(green) and the OSM footprints projected with the new heading (yellow). The two forest
cameras see only trunks and ground, with no mapped landmark, so they keep the installer
heading (σ 8°). The calibrated heading and its σ feed the positions, the tangential
uncertainty, the horizon fit and the viewer.

### Heading
Whole-track heading in `summary.json` is a retrospective description. The viewer
and video exporter instead use causal, per-observation motion forecasts.

### Short-term movement prediction

`pix2gps/predict.py` (model `imm-damped-velocity-v2`) forecasts positions 0.5–5 s
ahead with a causal two-model Kalman filter per track (IMM). One model is
"still/grazing" and the other "walking". In both, velocity decays over time
(integrated Ornstein-Uhlenbeck), so long horizons shrink towards the current
position instead of extrapolating a straight line. Each detection has its own
anisotropic noise: range error along the sightline is much larger than the
cross-range error. Outlying boxes are down-weighted. Every valid observation gets
a position forecast. A direction is shown only when the walking model dominates
and the velocity is clearly non-zero (walking ≥ 70%, z ≥ 2.5, heading 1σ ≤ 25°,
≥ 1.5 s of history). Hysteresis then keeps the direction until motion is clearly
gone (looser keep thresholds). Turns are limited to 60° per detection, and a single
outlying box holds the previous direction, so arrows do not flicker on and off.
`motion_sigma_*` are calibrated motion ellipses (87% of later positions fall
inside 2σ; a Gaussian gives 86%). `sigma_*` adds the camera calibration error of
the current position.

Rolling-origin backtest against every later same-track observation within 5 s,
all cameras (`python evaluate_predictions.py`, section `by_offset_range`). Targets
are *estimated* positions, not GPS:

| Offset | Pairs | v1 (old) vs staying put | v2 vs staying put | v2 direction error (median) |
|---|---|---|---|---|
| ≤ 1.5 s | 191 | +1.2% | **+5.7%** | (1 pair) |
| 1.5–3 s | 497 | −12.9% | **+6.9%** | 23° |
| 3–5 s | 479 | −20.3% | **+10.2%** | 12° |

v1 extrapolated straight lines and pointed 90–100° wrong on the field camera.
Parameters were chosen by leave-one-clip-out cross-validation: 19 of 20 folds
picked the same setting, and the cross-validated gains match the table. The animals
are mostly grazing, so the main gain comes from filtering out position noise.
Directions are shown on about 3% of observations, because most of the time the deer graze. 87% of them are
within 45° of the later movement, with no on/off blinks and no step jump above 45°
(earlier setting: 8%, 69%, 4 blinks). The direction sample is small (15 scored pairs).

**Display arrows.** For presentation the viewer shows a direction far more often than the strict forecast.
Each observation gets the best available *display* direction, labelled by its evidence: *confirmed* (the
forecast above), *likely* (velocity z ≥ 1, direction 1σ ≤ 60°), *recent trend* (net drift of the filtered
position over the last 6 s, ≥ 0.5 m) or *last direction* (held while the animal stays in view). Weaker tiers
turn at most 45° per detection. This puts an arrow on 61% of observations (strict forecast alone: 3%);
it points into the right half (within 90° of the later movement) 70% of the time and within 45° 57% of the
time, against 100% / 83% for confirmed arrows. Display directions are not scored as forecasts, never draw a
future path, and the toolbar can switch to *Confirmed only*.

Tracking now uses predicted box motion, size/spatial gates, explicit unmatched
assignments and a three-second gap limit. Invalid/nonanimal detections have no
track. Tracking and motion use only observations up to the displayed time; camera
calibration and species size priors still come from the offline dataset.

```bash
python calibrate_landmarks.py      # 1. camera heading from landmarks
python calibrate_horizon.py        # 2. field-camera pitch/roll (uses the calibrated heading)
python make_outputs.py --skip-maps  # 3. all data including out/predictions.json; no tile downloads
python viewer_data.py              # refresh the interactive viewer
python evaluate_predictions.py     # paired comparison against staying at the last position
python prepare_viewer_assets.py    # one-time satellite/Leaflet download; cached for offline playback
python make_video.py --offline     # regenerate satellite demos using saved basemaps
python -m unittest discover -s tests -v
python serve_viewer.py             # open http://127.0.0.1:8001/viewer.html (supports video seeking)
```

The viewer also has:

- **Landmarks** (toggle): matched buildings on the map, the calibrated vs installer
  heading line, white landmark boxes in the expanded field-camera view, and a
  calibration note in the inspection panel.
- **Activity** (toggle): a heatmap of where animals usually are. It is a kernel density
  of all detections (5 m cells for the field camera, 1.5 m for the forest cameras),
  scaled per camera and filterable by morning, afternoon or night recordings.
- **Species and group overview** in the counter: same-species animals within 25 m of
  each other are shown as a group ("068 · group of 3 roe deer"). "sp." means the
  species is uncertain.
- **Event log**: observations, movement starts and proximity warnings during the
  replay, with recorded time (Swedish time), camera, species and distance. Click an
  entry to open the camera. **Export log CSV** saves the session log, and
  **All detections CSV** saves every detection in the dataset with position,
  uncertainty, motion and camera heading source.

The viewer shows observed trails and dashed future paths, heading, speed, status,
and uncertainty, with a 1/3/5-second selector. One second is the default; longer
horizons are experimental. Missing/uncertain forecasts never use whole-clip
heading as a fallback. Detections exist only every 1–1.5 s, so the viewer
interpolates boxes, map dots and arrow directions between a track's detections
for display only (recorded replay). Proximity alerts and forecasts still use
only the latest observation. `make_video.py` also uses the causal one-second forecast;
the three bundled default MP4 demos have been regenerated with satellite imagery.
Offline mode uses saved basemaps and reports missing imagery instead of silently
replacing it with a black plot. Other demo clips must be regenerated explicitly.

Initial proxy backtest on the supplied clips (fixed offline calibration):

| Horizon | Scored / eligible pairs | Mean forecast error | Stay-put error |
|---|---:|---:|---:|
| 1 s | 8 / 107 | 0.38 m | 0.50 m |
| 3 s | 8 / 115 | 1.03 m | 0.91 m |
| 5 s | 4 / 72 | 2.14 m | 1.15 m |

Targets are later **estimated** positions, not measured GPS. Both methods use the
same scored pairs; abstentions reduce coverage. This small, in-sample check does
not establish real-world accuracy. Longer forecasts currently underperform the
stay-put baseline. The model cannot infer intention or anticipate sudden turns;
labelled tracks and held-out GPS measurements are needed to validate improvements.

## Map reference: true distance to the tree line (field camera 068)

The field camera looks across open pasture to a forest edge. That edge shows up in the video and in Lantmäteriet's orthophoto (aerial photo), so the map provides a **known true distance** in every direction the camera looks.

1. **Orthophoto.** Lantmäteriet's aerial photo comes from the WMS service behind [Min karta](https://minkarta.lantmateriet.se/) (`/map/ortofoto`, SWEREF 99 TM, 0.25 m per pixel). It is cached in `data/lm/` but not committed; the code re-downloads it.
2. **Tree line.** Rays are cast from the camera every 0.5° of bearing. Each ray stops at the first stretch of at least 8 m of textured or dark pixels (forest) that has at least 30 m of mostly forest behind it, which rejects bushes and hedges. The result is the true distance per bearing: **207–339 m, and 211 m straight ahead**. The line is cut at 127.5°, the field's south-east corner, because beyond it the rays hit a road verge rather than forest. That cut is the one manual step. SWEREF grid north is rotated −2.1° from true north here, and the code corrects for it.
3. **Check: the map line lands on the video's tree line.** Projected into the camera with the calibration from the animals and the horizon, plus EU-DEM terrain, the map tree line falls on the observed field edge to within a 2–3 px median offset, with no fitting. A refit of tilt and roll to the map line gives 19.6° / −0.5° (residual: median −0.7 px, RMS 5 px).
4. **New range cue, `R_map`.** In the animal's own image column, the angle between its feet and the tree line is measured locally. The map gives the true distance and terrain height of that tree-line point. Together they give the true elevation angle of the feet, which is cast onto the terrain. This cancels errors in tilt, roll and lens centre. For the field camera `R_map` replaces the ground cue in the fused distance.
5. **Animal size from the map.** `H_map` = R_map × angular height gives each animal's height without using the species prior.

**Results** (`eval_map_reference.py`, 202 field detections): `R_map` agrees with the size-based range (median ratio 0.97, 14% spread per detection). The implied box height is 0.91 m, against the GBIF roe-deer prior of 0.95 m. Per clip the ratios are 0.82–1.20. Clip `c9cb37b5` measures its animal at 1.08 m, so it may be a larger deer; `f4266a01` and `0b427db5` measure 0.78 m.

**Limits:**
- **Mounting height.** The map fixes the elevation reference, but camera mounting height is still unknown. `R_map` scales with it: 29 / 39 / 48 m at h = 1.2 / 1.85 / 2.5 m. Here h comes from the animal sizes, so `R_map` is not fully independent of them. **One tape-measure reading of the camera height on site makes the method independent of species and size.**
- **Heading.** The tree line does not fix the heading (yaw). The fit changes too little between −3° and +10° to decide, so the hand-set 90° is kept.
- **Imagery date.** The orthophoto is from summer and the video from November. The forest edge is the same.

In the videos (`out/demo_<field clip>.mp4`) the green line is the map tree line with true-distance ticks. The map panel uses the Lantmäteriet orthophoto. `viewer.html` shows the same green line in the camera view and on the map, and adds a "map cue" column.

## Assumptions and limitations

- **FOV and lens model.** 110° across the image circle, equidistant model. The horizon fit supports this model (0.26° RMS) but cannot pin down the FOV alone. FOV error scales all ranges, about ±5% per ±5°.
- **Posture factor.** Box height is assumed to be 1.12 × shoulder height (head up vs grazing), with an 18% spread. This is my assumption, not measured.
- **Forest cameras** assume a flat ground plane and roll = 0. The 25 m DEM is too coarse and is contaminated by canopy there.
- **Errors in metadata.** Heading error (σ 8°) and camera-position error (σ 3 m) are included in the uncertainty ellipses but not corrected, so the whole map can rotate or shift together.
- **False alarms.** Detections with BioCLIP "not an animal" > 0.5 or score < 0.5 are excluded. Clip `8aa67e49` (dark box, uncertain species) should be treated as doubtful.
- **No ground truth.** Validating accuracy needs a test: walk a person or object of known height to GPS-logged positions in front of a camera, then compare. That fits the hackathon and makes a good demo video.

## Files
`pix2gps/` contains the lens, solver, species (GBIF), bio (BioCLIP), terrain, geo and pipeline modules. `data/` holds the cached OSM, DEM, GBIF, tile and BioCLIP outputs. `out/` holds the results.
Data sources: GBIF (CC0/CC-BY), OpenStreetMap (ODbL), EU-DEM via OpenTopoData, Lantmäteriet orthophoto (via Min karta WMS), and Esri World Imagery (display only).


### Interactive showcase

The viewer starts on the field camera. **Showcase** seeks to an available movement
forecast at 6 seconds and enables elevation shading. Select an animal in the
camera image or with its track button to focus the map and terrain profile.
Scrub the timeline, change playback speed, or use **Next prediction** to explore.
The large direction glyph has a fixed display size; its length is not distance.

For camera 068, the terrain profile uses the cached EU-DEM and shows ground height
relative to the camera, its sightline, and the separate range cues. Relief shading
interpolates a 25 m grid: it is not a high-resolution survey or route predictor.
The detail view also shows the **map reference**: the true distance to the Lantmäteriet tree line in
the animal's view, the map-anchored range `R_map` and the animal height `H_map`. The green tree line
with true-distance labels is drawn in the camera view and on the map (toggle **Tree line**).
Forest cameras explicitly retain the flat-ground assumption. All map and library
assets load locally; the demo needs no external requests after asset preparation.
