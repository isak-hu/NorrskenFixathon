"""Evaluate frozen, causal forecasts against later *estimated* animal positions.

This is a rolling-origin proxy backtest, not a GPS accuracy measurement. The
localisation/calibration is fixed offline and track identity is not ground truth.
Only exact timestamps on the same clip and track are paired; no interpolation,
fitting, or prediction generation happens here. Persistence is scored on the
identical origin/target pairs as the motion forecast; abstentions reduce coverage.

Two views are reported:
* by_horizon_s: targets exactly t+h for each exported horizon h.
* by_offset_range: every later same-track observation within the longest
  horizon, at its true time offset (needs a forecast exported for that offset).
  Detections are 1-2 s apart and cameras differ, so this covers all cameras.
  A missing forecast counts as "stay at the last position" (system error), and
  motion ellipses are checked for calibration (2D Gaussian: 39% / 86% inside 1 / 2 sigma).

Run after make_outputs.py:
    python evaluate_predictions.py
"""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median


TIME_TOLERANCE_S = 1e-6
MIN_DIRECTION_DISPLACEMENT_M = 1.0
OFFSET_RANGES_S = {"0-1.5": (0.0, 1.5), "1.5-3": (1.5, 3.0), "3-5": (3.0, 5.0)}


def _number(value):
    try:
        value = float(value)
    except (ValueError, TypeError):
        return None
    return value if math.isfinite(value) else None


def _animal(value):
    return value is True or (isinstance(value, str) and value.lower() == "true")


def _summary(samples, eligible):
    """All paired metrics use exactly the same samples for both methods."""
    forecast = [s["forecast_error_m"] for s in samples]
    persistence = [s["persistence_error_m"] for s in samples]
    direction = [s["direction_error_deg"] for s in samples
                 if s["direction_error_deg"] is not None]
    fmean = mean(forecast) if forecast else None
    pmean = mean(persistence) if persistence else None
    return {
        "eligible_origin_target_pairs": eligible,
        "evaluated_pairs": len(samples),
        "coverage": len(samples) / eligible if eligible else None,
        "forecast_mean_error_m": fmean,
        "forecast_median_error_m": median(forecast) if forecast else None,
        "persistence_mean_error_m": pmean,
        "persistence_median_error_m": median(persistence) if persistence else None,
        "mean_error_reduction_m": pmean - fmean if forecast else None,
        "mean_error_reduction_fraction": (pmean - fmean) / pmean if pmean else None,
        "forecast_beats_persistence_fraction": (
            mean(f < p for f, p in zip(forecast, persistence)) if forecast else None
        ),
        "direction_pairs": len(direction),
        "direction_mean_error_deg": mean(direction) if direction else None,
        "direction_median_error_deg": median(direction) if direction else None,
    }


def evaluate(rows, document):
    """Return a JSON-safe evaluation report from CSV-like rows and predictions.

    Coverage uses every valid animal origin with a same-track future observation,
    even if its prediction is missing. Empty/invalid/nonanimal tracks are excluded.
    Duplicate track/time records are rejected instead of choosing an identity.
    """
    horizons = document.get("horizons_s", [1, 3, 5])
    if not horizons or any(_number(h) is None or float(h) <= 0 for h in horizons):
        raise ValueError("horizons_s must contain positive finite seconds")
    horizons = sorted(set(float(h) for h in horizons))
    rows = list(rows)
    accepted = []
    timelines = defaultdict(list)
    for r in rows:
        t, e, n = (_number(r.get(k)) for k in ("t", "E", "N"))
        if not (r.get("clip") and r.get("track") and _animal(r.get("is_animal"))):
            continue
        if t is None or e is None or n is None:
            continue
        p = dict(r, t=t, E=e, N=n)
        accepted.append(p)
        timelines[(r["clip"], r["track"])].append(p)

    times = {}
    for key, positions in timelines.items():
        positions.sort(key=lambda r: r["t"])
        times[key] = [r["t"] for r in positions]
        if any(b - a <= TIME_TOLERANCE_S for a, b in zip(times[key], times[key][1:])):
            raise ValueError(f"Ambiguous duplicate observation time for track {key}")

    def exact_position(clip, track, t):
        key = (clip, track)
        ts = times.get(key, [])
        i = bisect_left(ts, t)
        for j in (i, i - 1):
            if 0 <= j < len(ts) and abs(ts[j] - t) <= TIME_TOLERANCE_S:
                return timelines[key][j]
        return None

    predictions = {}
    unmatched_predictions = 0
    for p in document.get("predictions", []):
        t = _number(p.get("t"))
        origin = exact_position(p.get("clip"), p.get("track"), t) if t is not None else None
        if origin is None:
            unmatched_predictions += 1
            continue
        key = (origin["clip"], origin["track"], origin["t"])
        if key in predictions:
            raise ValueError(f"Duplicate prediction for origin {key}")
        predictions[key] = p

    statuses = Counter()
    points_by_origin = {}
    for r in accepted:
        key = (r["clip"], r["track"], r["t"])
        p = predictions.get(key)
        statuses[str(p.get("status", "unknown")) if p else "missing_prediction"] += 1
        points = {}
        for point in (p.get("points", []) if p else []):
            h = _number(point.get("horizon_s"))
            if h is None:
                continue
            if h in points:
                raise ValueError(f"Duplicate prediction horizon {h} for origin {key}")
            points[h] = point
        points_by_origin[key] = points

    by_horizon = {}
    for horizon in horizons:
        samples = []
        eligible = 0
        by_camera = defaultdict(list)
        camera_eligible = Counter()
        skipped = Counter()
        for origin in accepted:
            target = exact_position(origin["clip"], origin["track"], origin["t"] + horizon)
            if target is None:
                continue
            eligible += 1
            cam = str(origin.get("cam", "unknown"))
            camera_eligible[cam] += 1
            key = (origin["clip"], origin["track"], origin["t"])
            point = points_by_origin[key].get(horizon)
            if point is None:
                p = predictions.get(key)
                skipped[str(p.get("status", "no_forecast")) if p else "missing_prediction"] += 1
                continue
            e, n = _number(point.get("E")), _number(point.get("N"))
            if e is None or n is None:
                skipped["invalid_forecast"] += 1
                continue
            de, dn = target["E"] - origin["E"], target["N"] - origin["N"]
            pe, pn = e - origin["E"], n - origin["N"]
            displacement = math.hypot(de, dn)
            direction_error = None
            if displacement >= MIN_DIRECTION_DISPLACEMENT_M and math.hypot(pe, pn) > 1e-9:
                actual = math.atan2(de, dn)
                predicted = math.atan2(pe, pn)
                direction_error = abs(math.degrees((predicted - actual + math.pi) % (2 * math.pi) - math.pi))
            sample = {
                "forecast_error_m": math.hypot(e - target["E"], n - target["N"]),
                "persistence_error_m": displacement,
                "direction_error_deg": direction_error,
            }
            samples.append(sample)
            by_camera[cam].append(sample)
        report = _summary(samples, eligible)
        report["unscored_eligible_pairs_by_status"] = dict(sorted(skipped.items()))
        report["by_camera"] = {
            cam: _summary(by_camera[cam], camera_eligible[cam]) for cam in sorted(camera_eligible)
        }
        by_horizon[f"{horizon:g}"] = report

    by_offset = _offset_ranges(accepted, timelines, predictions, points_by_origin, max(horizons))

    abstaining = sum(count for status, count in statuses.items() if status != "moving")
    return {
        "evaluation_type": "rolling_origin_estimated_position_proxy",
        "model": document.get("model", "unspecified"),
        "limitations": [
            "Targets are estimated positions from the same localisation pipeline, not measured GPS ground truth.",
            "Camera calibration and species/size priors are fixed offline using the supplied dataset; this is not end-to-end live validation.",
            "Track identity is inferred and can be wrong, especially around occlusions and crossings.",
            "Only exact future observations on the same clip and track are scored; no interpolation is used.",
            "Forecast and persistence errors use identical pairs; coverage shows how often forecasts are available.",
            "This backtest scores exported forecasts and cannot independently prove their causal generation.",
        ],
        "timestamp_tolerance_s": TIME_TOLERANCE_S,
        "minimum_direction_displacement_m": MIN_DIRECTION_DISPLACEMENT_M,
        "position_rows": len(rows),
        "valid_animal_origins": len(accepted),
        "matched_prediction_origins": len(predictions),
        "unmatched_prediction_records": unmatched_predictions,
        "status_counts": dict(sorted(statuses.items())),
        "status_rates": {k: v / len(accepted) for k, v in sorted(statuses.items())} if accepted else {},
        "nonmoving_or_missing_status_rate": abstaining / len(accepted) if accepted else None,
        "by_horizon_s": by_horizon,
        "by_offset_range": by_offset,
    }


def _offset_ranges(accepted, timelines, predictions, points_by_origin, longest):
    """Score every later observation within the longest horizon at its true offset."""
    rows = []
    for origin in accepted:
        key = (origin["clip"], origin["track"], origin["t"])
        p = predictions.get(key)
        points = points_by_origin.get(key, {})
        for target in timelines[(origin["clip"], origin["track"])]:
            offset = target["t"] - origin["t"]
            if offset <= TIME_TOLERANCE_S:
                continue
            if offset > longest + TIME_TOLERANCE_S:
                break
            point = next((q for h, q in points.items() if abs(h - offset) <= TIME_TOLERANCE_S), None)
            e = _number(point.get("E")) if point else None
            n = _number(point.get("N")) if point else None
            de, dn = target["E"] - origin["E"], target["N"] - origin["N"]
            persistence = math.hypot(de, dn)
            forecast = math.hypot(e - target["E"], n - target["N"]) if e is not None and n is not None else None
            inside = None
            cov = point.get("motion_covariance") if point else None
            if forecast is not None and cov:
                (a, b), (c, d) = cov
                det = a * d - b * c
                if det > 0:
                    re, rn = e - target["E"], n - target["N"]
                    inside = (d * re * re - (b + c) * re * rn + a * rn * rn) / det
            direction = None
            if (p and p.get("status") == "moving" and _number(p.get("heading_deg")) is not None
                    and persistence >= MIN_DIRECTION_DISPLACEMENT_M):
                actual = math.degrees(math.atan2(de, dn))
                direction = abs((float(p["heading_deg"]) - actual + 180) % 360 - 180)
            rows.append(dict(offset=offset, cam=str(origin.get("cam", "unknown")), forecast=forecast,
                             persistence=persistence, mahalanobis2=inside, direction=direction))

    def summary(selected):
        if not selected:
            return {"pairs": 0}
        system = [r["forecast"] if r["forecast"] is not None else r["persistence"] for r in selected]
        persistence = [r["persistence"] for r in selected]
        m2 = [r["mahalanobis2"] for r in selected if r["mahalanobis2"] is not None]
        direction = [r["direction"] for r in selected if r["direction"] is not None]
        return {
            "pairs": len(selected),
            "forecast_coverage": mean(r["forecast"] is not None for r in selected),
            "system_mean_error_m": mean(system),
            "persistence_mean_error_m": mean(persistence),
            "mean_error_reduction_fraction": 1 - mean(system) / mean(persistence) if mean(persistence) else None,
            "system_beats_persistence_fraction": mean(a < b for a, b in zip(system, persistence)),
            "inside_motion_1sigma_fraction": mean(v <= 1 for v in m2) if m2 else None,
            "inside_motion_2sigma_fraction": mean(v <= 4 for v in m2) if m2 else None,
            "direction_pairs": len(direction),
            "direction_median_error_deg": median(direction) if direction else None,
            "direction_within_45deg_fraction": mean(v < 45 for v in direction) if direction else None,
        }

    report = {}
    for name, (low, high) in OFFSET_RANGES_S.items():
        selected = [r for r in rows if low < r["offset"] <= high + TIME_TOLERANCE_S]
        report[name] = summary(selected)
        report[name]["by_camera"] = {cam: summary([r for r in selected if r["cam"] == cam])
                                     for cam in sorted({r["cam"] for r in selected})}
    return report


def _file_provenance(path):
    path = Path(path)
    return {"path": path.as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positions", type=Path, default=Path("out/positions.csv"))
    parser.add_argument("--predictions", type=Path, default=Path("out/predictions.json"))
    parser.add_argument("--output", type=Path, default=Path("out/prediction_evaluation.json"))
    args = parser.parse_args(argv)
    with args.positions.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    with args.predictions.open(encoding="utf-8") as f:
        document = json.load(f)
    report = evaluate(rows, document)
    report["provenance"] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "positions": _file_provenance(args.positions),
        "predictions": _file_provenance(args.predictions),
        "evaluator": _file_provenance(__file__),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Proxy evaluation against estimated positions (not GPS ground truth):")
    for h, result in report["by_horizon_s"].items():
        count, eligible = result["evaluated_pairs"], result["eligible_origin_target_pairs"]
        if count:
            print(f"  +{h}s: {count}/{eligible} pairs; mean forecast error "
                  f"{result['forecast_mean_error_m']:.2f} m vs persistence "
                  f"{result['persistence_mean_error_m']:.2f} m")
        else:
            print(f"  +{h}s: no scored forecasts ({eligible} eligible pairs)")
    print("All later observations within the longest horizon, at their true offsets (all cameras):")
    for name, result in report["by_offset_range"].items():
        if result["pairs"]:
            line = (f"  {name} s: {result['pairs']} pairs, forecast coverage {100 * result['forecast_coverage']:.0f}%; "
                    f"mean error {result['system_mean_error_m']:.2f} m vs persistence {result['persistence_mean_error_m']:.2f} m "
                    f"({100 * result['mean_error_reduction_fraction']:+.1f}%)")
            if result["inside_motion_2sigma_fraction"] is not None:
                line += f"; inside 2-sigma {100 * result['inside_motion_2sigma_fraction']:.0f}%"
            if result["direction_pairs"]:
                line += (f"; direction median {result['direction_median_error_deg']:.0f} deg "
                         f"({result['direction_pairs']} pairs)")
            print(line)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
