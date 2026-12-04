# Flox Track 1: Where exactly is that moose?

## Run it
```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python calibrate.py   # self-calibrate height/tilt per camera -> calib.json
.venv/bin/python locate.py      # every box -> lat/lon ± error -> positions.js
.venv/bin/python overlay.py     # distance rings drawn into the frames -> out/overlay_*.jpg
open map.html                   # video + satellite map, synced (needs internet for tiles)
```
`geo.py` = lens + projection maths (`python geo.py` runs its self-check). `animals.py` = species → height prior (GBIF-weighted).

## The concept
**A trail camera that calibrates itself from the animals it watches, and draws the map into its own view.**
Flox installers place cameras by hand, with a few metres of position error and about 10° of heading error. We turn every camera into a measuring instrument with no extra installation work.

Three ideas that set us apart:
1. **Map in the camera (AR overlay).** We project distance rings, compass bearings and field edges from the satellite view into the fisheye video. You can see straight away whether the calibration is right. See `research/overlay_mock_068.jpg`.
2. **Self-calibration from animals.** Every passing deer is a measuring stick of known size. The more animals the camera sees, the better its calibration and the smaller the error areas.
3. **Two-way link.** Click a pixel and a pin appears on the map; click the map and a crosshair appears in the video.

## Key insight from the data
- **Bearing (left/right) is easy.** It comes from the box's x position plus the camera heading.
- **Distance is the hard part.** The usual method, intersecting the line of sight with flat ground, falls apart far away because the error grows with distance². In the mock overlay the 50, 100 and 200 m rings sit within about 15 px of each other, and all the field camera's deer are in that band.
- **Body size gives a second distance estimate.** Its error grows only linearly with distance. We combine both.

## Tech map
| Tech | What it is | Why we use it | How it works |
|---|---|---|---|
| Fisheye lens model | Maths that relates a pixel to a direction | The lens bends lines, so a normal camera model is wrong | Equidistant model: distance from image centre r = f·θ (θ = angle off the lens axis). We find f and the centre from the image circle |
| Pose fit | Finding camera height, tilt and heading correction | None of these were recorded | Least squares (scipy): choose the values that best match landmarks, the horizon and the animal sizes |
| Ground method | Distance from where the line of sight hits the ground | Accurate when the animal is close | d = height / tan(angle below the horizon) |
| Size method | Distance from how big the animal looks | Accurate when the animal is far | d ≈ real height × f / box height in px |
| Fusion | Combining the two distances | One number with an honest uncertainty | Weighted average: the more certain estimate counts more. The uncertainty becomes the error area on the map |
| BioCLIP | Vision model that recognises species with no training | Species decides body size; the edge model's labels are messy ("Cattle, Turkey, Wapiti") | Compares the animal crop with text such as "a photo of a fallow deer" and picks the best match |
| GBIF | Global database of species sightings | Which animals actually live here: fox, fallow deer, wild boar, roe deer. No wapiti | Combined with BioCLIP: P(species) ∝ image score × how common it is locally |
| Movebank | GPS-collar tracks of real animals | Shows whether our tracks are physically possible | Typical and maximum deer speeds; reject jumps that are too fast, and compare our speed distribution with theirs |
| Esri / Lantmäteriet imagery | Aerial photos at 0.15–0.3 m per pixel | The "satellite view" we calibrate against | Map tiles in Leaflet; we trace landmarks and the field edge on them |
| Copernicus land cover and elevation | Coarse (10 m) map layers | Context: forest or field, slopes. Too coarse for positioning | Layers on the map; optional |
| Leaflet | Web map library | Demo UI | HTML page with satellite tiles, tracks and error areas |
| *Optional:* SAM2, MegaDetector | Segmentation model / camera-trap detector | Better foot point / fills in missed boxes | Only if time allows |

## How self-calibration works
1. Species (BioCLIP + GBIF) gives a known body size, which gives a **size distance** for each detection. This needs only the lens model, not height or tilt.
2. The **ground distance** of the same detection depends on the unknown height and tilt.
3. Pick the height and tilt that make ground distance ≈ size distance across *all* detections. More animals give a tighter fit.
4. Heading: correct it once using 2–3 landmarks (houses, the ends of the tree line, field corners) clicked on the map and in the frame.

## How the projection works (map → camera)
The same maths as pixel → map, run backwards:
map point → metres east/north of the camera → rotate by heading and tilt → angle θ off the lens axis → pixel at r = f·θ.
Draw rings (10/25/50/100/200 m), bearing lines and the field boundary as lines made of many such points.
If the projected field edge lands on the real one, the calibration is right.

## Build order (the demo works after every step)
1. Lens model + overlay on camera 068 (field). Tune by hand until the horizon fits.
2. Pixel → GPS for all detections in camera 068, shown on the map.
3. Size method + BioCLIP/GBIF + fusion → error areas.
4. Automatic self-calibration (the fit in "How self-calibration works").
5. Tracks + Movebank check, video synced with the map.
6. Forest cameras (013, 067). Harder: from above you only see treetops.
7. Stretch: danger zones (roads) or disaster/unusual-movement layer.

## Open questions for the meeting
- Who owns what: geometry/fit, AI (BioCLIP+GBIF), UI (map+overlay)?
- Python backend producing JSON + a static HTML front end. OK?
- Request Movebank access tonight? (Some datasets need approval.)
