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
.venv/bin/python calibrate_horizon.py  # field camera horizon (+ terrain) -> pix2gps/horizon_068.json
.venv/bin/python make_outputs.py       # out/positions.csv, positions.geojson, summary.json, map_*.png
.venv/bin/python make_video.py         # out/demo_<clip>.mp4 (camera view + live map)
```

## Results (20 clips, 534 detections)

| Camera | Pitch source | Pitch | Est. mounting height | Range of animals |
|---|---|---|---|---|
| 013 forest | animals | 15.4° ± 1.8 | 1.72 ± 0.35 m | 3–19 m |
| 067 forest | animals | 21.0° ± 1.3 | 1.77 ± 0.17 m | 3–15 m |
| 068 field | horizon + terrain | 19.3° | 1.70 ± 0.05 m | 24–91 m (median 39 m) |

(± values are bootstrap over clips.)

### Checks (there is no ground truth, so these are consistency checks, not accuracy measurements)

1. **Two independent pitch estimates agree.** For the field camera, pitch from animal sizes alone was 15.1°. Pitch from the horizon was 16.8° assuming flat ground, and about 15.6° after allowing for the field edge sitting above the true horizon. The two estimates use independent cues and agree to within about 1–2°.
2. **Terrain explains an outlier.** With flat ground the field camera came out 3.2 m high. EU-DEM shows the field drops about 1.6 m where the deer stand. Correcting for that gives 1.70 m, the same as the two forest cameras.
3. **Land-use plausibility.** 100% of field-camera positions fall in OSM farmland and 0% in buildings. 100% of camera 013 positions fall in OSM forest, and 72% of camera 067's.
4. **Heading landmarks.** Buildings visible on the field camera's tree line, clicked by hand once, match OSM buildings if the true heading is about 3–5° left of the hand-set 90°. That is within the stated ±10°. The match is not unique, so no correction is applied.
5. **BioCLIP.** On close or daytime crops it gives roe deer at 0.90–0.98. On 20 px field crops and dark IR crops it is near-uniform. That uncertainty is carried into the size prior and labelled "species uncertain".

### Heading
7 of 38 tracks show significant movement, for example one roe deer walking at 1.2 m/s on a bearing of 264° ± 9°. Most animals were grazing or standing still. For those the prototype reports "stationary / undetermined" rather than a made-up direction.

## Assumptions and limitations

- **FOV and lens model.** 110° across the image circle, equidistant model. The horizon fit supports this model (0.26° RMS) but cannot pin down the FOV alone. FOV error scales all ranges, about ±5% per ±5°.
- **Posture factor.** Box height is assumed to be 1.12 × shoulder height (head up vs grazing), with an 18% spread. This is my assumption, not measured.
- **Forest cameras** assume a flat ground plane and roll = 0. The 25 m DEM is too coarse and is contaminated by canopy there.
- **Errors in metadata.** Heading error (σ 8°) and camera-position error (σ 3 m) are included in the uncertainty ellipses but not corrected, so the whole map can rotate or shift together.
- **False alarms.** Detections with BioCLIP "not an animal" > 0.5 or score < 0.5 are excluded. Clip `8aa67e49` (dark box, uncertain species) should be treated as doubtful.
- **No ground truth.** Validating accuracy needs a test: walk a person or object of known height to GPS-logged positions in front of a camera, then compare. That fits the hackathon and makes a good demo video.

## Files
`pix2gps/` contains the lens, solver, species (GBIF), bio (BioCLIP), terrain, geo and pipeline modules. `data/` holds the cached OSM, DEM, GBIF, tile and BioCLIP outputs. `out/` holds the results.
Data sources: GBIF (CC0/CC-BY), OpenStreetMap (ODbL), EU-DEM via OpenTopoData, and Esri World Imagery (display only).
