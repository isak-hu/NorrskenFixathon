# Pixel to GPS: Flox edge camera clips with camera position and heading

20 short clips from three Flox edge cameras at Sättra Gård, near Stockholm. Each clip shows
one or more animals. For every clip you get the camera's GPS position, its compass heading, and
the edge model's bounding boxes per frame. The task is to turn a box in the image into a
position on the map.

## What is in the folder

| Path | Content |
|---|---|
| `videos/<site>/<camera>/<time>_<id>.mp4` | The clip. H.264, 1920x1080, 30 s, 60 frames at 2 frames per second. |
| `detections/<site>/<camera>/<time>_<id>.json` | Same metadata as below plus `frames`: one entry per box. |
| `events.jsonl`, `events.csv` | One row per clip. |
| `cameras.json` | One row per camera placement: position, heading, clip count, classes. |

## Camera placements

| Site | Device | Latitude | Longitude | Heading | Clips | View |
|---|---|---|---|---|---|---|
| sattra_gard_boat_storage | EDGE-001-000013 | 59.406689 | 17.467525 | 174° | 8 | Pine forest floor, 4 day and 4 night clips |
| sattra_gard_boat_storage | EDGE-001-000067 | 59.407008 | 17.467650 | 178° | 6 | Pine forest floor with one trunk in front, 2 day and 4 night clips |
| sattra_gard_field | EDGE-001-000068 | 59.412076 | 17.466778 | 90° | 6 | Open field with a tree line at the far end, all day clips, several deer at once |

## Fields

- `camera_lat`, `camera_lon`: camera position in WGS84 degrees. Set by hand on a map by the installer.
- `camera_heading_deg`: compass direction the lens points to. 0 = north, 90 = east, clockwise. Set by hand.
- `event_time_utc`, `event_time_local`: start of the clip.
- `class`, `class_confidence`: the edge model's decision for the clip. `taxa_names_en` lists the names in plain English.
- `frames[].frame_index`: frame number in the clip, starting at 0. Time in the clip = `frame_index / 2` seconds.
- `frames[].bbox`: `[x, y, width, height]` of the box, top-left corner, as a fraction of image width and height.
- `frames[].score`: model confidence for that box.

## What you need to know before you start

- **The lens is a fisheye.** The picture is a circle with a dark border. Straight lines bend, so a
  pinhole camera model is wrong away from the image centre. Estimate the lens model first.
- **There is no ground truth for the animal's position.** Only the camera position and heading are
  known. Mounting height, tilt and field of view are not recorded. Recover them from the scene:
  tree trunks, the tree line, buildings and field edges are visible both in the clips and in
  aerial imagery of the same coordinates.
- **Position and heading are approximate.** Both were entered by hand. Expect a few metres and
  roughly 10 degrees of error.
- **Boxes come from the edge model, not from a person.** Some are false alarms, for example lens
  glare at night. Night clips are infrared and monochrome.
- No clip shows a person or a vehicle. Every clip was also checked by eye.
