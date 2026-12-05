import json
import unittest

import numpy as np

from pix2gps.predict import ForecastConfig, MotionForecaster, predict_detections

CAMERA = dict(camera_lat=59.4, camera_lon=17.4)


def observation(t, e, n, **overrides):
    d = dict(clip="clip", cam="cam", track="clip-1", frame=int(t * 2), t=t,
             E=e, N=n, R=max(1, np.hypot(e, n)), bearing=np.degrees(np.arctan2(e, n)) % 360,
             sig_rad=3.1, sig_tan=3.1, box=[500, 300, 100, 200],
             score=0.95, p_notanimal=0.01, w_ground=0.8)
    d.update(overrides)
    return d


def sequence(velocity=(1.0, 0.0), stop=None):
    return [observation(t, 5 + velocity[0] * (min(t, stop) if stop is not None else t),
                        5 + velocity[1] * (min(t, stop) if stop is not None else t))
            for t in np.arange(0, 10.1, 0.5)]


class PredictionTests(unittest.TestCase):
    def test_constant_motion_cardinal_directions(self):
        for velocity, expected in [((1, 0), 90), ((0, 1), 0), ((-1, 0), 270), ((0, -1), 180)]:
            forecaster = MotionForecaster()
            for d in sequence(velocity):
                result = forecaster.update(d, CAMERA)
            self.assertEqual(result["status"], "moving")
            difference = (result["heading_deg"] - expected + 180) % 360 - 180
            self.assertLess(abs(difference), 2)
            unit = np.array(velocity, dtype=float)
            progress = [np.dot([p["E"] - d["E"], p["N"] - d["N"]], unit) for p in result["points"]]
            # Forecasts move along the heading, further for longer horizons, but the
            # damped velocity never overshoots straight-line continuation.
            self.assertTrue(all(b > a for a, b in zip(progress, progress[1:])))
            for p, ahead in zip(result["points"], progress):
                self.assertGreater(ahead, 0.4 * p["horizon_s"])
                self.assertLessEqual(ahead, p["horizon_s"] + 0.05)

    def test_stationary_jitter_has_no_arrow(self):
        rng = np.random.default_rng(42)
        forecaster = MotionForecaster()
        for t in np.arange(0, 15, 0.5):
            result = forecaster.update(observation(t, 5 + rng.normal(0, .04), 5 + rng.normal(0, .04)), CAMERA)
        self.assertEqual(result["status"], "stationary")
        self.assertIsNone(result["heading_deg"])
        # A position forecast is still given; it stays where the animal stands.
        self.assertTrue(result["points"])
        for point in result["points"]:
            self.assertLess(np.hypot(point["E"] - 5, point["N"] - 5), 0.2)

    def test_future_cannot_change_existing_forecasts(self):
        observations = sequence()
        prefix = predict_detections(observations[:10], {"cam": CAMERA})["predictions"]
        observations[-1]["E"] = 10000
        full = predict_detections(observations, {"cam": CAMERA})["predictions"]
        self.assertEqual(prefix, full[:10])

    def test_outlier_holds_direction_then_recovers(self):
        forecaster = MotionForecaster()
        for d in sequence()[:14]:
            forecaster.update(d, CAMERA)
        result = forecaster.update(observation(7, 80, -40), CAMERA)
        # One wild box neither switches the arrow off nor rotates it.
        self.assertEqual(result["status"], "moving")
        self.assertLess(abs(result["heading_deg"] - 90), 10)
        for d in sequence()[15:]:
            result = forecaster.update(d, CAMERA)
        self.assertEqual(result["status"], "moving")
        self.assertLess(abs(result["heading_deg"] - 90), 10)

    def test_noisy_walk_does_not_flicker(self):
        rng = np.random.default_rng(7)
        forecaster = MotionForecaster()
        statuses = []
        for t in np.arange(0, 20, 1.0):
            statuses.append(forecaster.update(observation(t, 5 + 0.6 * t + rng.normal(0, .15), 5 + rng.normal(0, .15)), CAMERA)["status"])
        first = statuses.index("moving")
        self.assertTrue(all(s == "moving" for s in statuses[first:]), statuses)

    def test_heading_turns_at_limited_rate(self):
        forecaster = MotionForecaster()
        for t in range(0, 10):
            result = forecaster.update(observation(t, 5 + t, 5), CAMERA)
        previous = result["heading_deg"]
        for t in range(10, 20):
            result = forecaster.update(observation(t, 14 - (t - 10), 5), CAMERA)
            if result["status"] == "moving":
                self.assertLessEqual(abs((result["heading_deg"] - previous + 180) % 360 - 180), 60 + 1e-6)
                previous = result["heading_deg"]
            else:
                previous = None
                break

    def test_stop_suppresses_old_direction(self):
        forecaster = MotionForecaster()
        results = [forecaster.update(d, CAMERA) for d in sequence(stop=5)]
        self.assertTrue(any(r["status"] == "moving" for r in results[:11]))
        self.assertNotEqual(results[14]["status"], "moving")
        self.assertNotEqual(results[-1]["status"], "moving")

    def test_display_direction_tiers(self):
        forecaster = MotionForecaster()
        results = [forecaster.update(d, CAMERA) for d in sequence(stop=5)]
        kinds = [r.get("display_kind") for r in results]
        self.assertIn("confirmed", kinds)
        # Before the confirmed arrow, weaker evidence already shows a direction.
        self.assertLess(next(i for i, k in enumerate(kinds) if k), kinds.index("confirmed"))
        last = results[-1]
        self.assertNotEqual(last["status"], "moving")  # status stays honest
        self.assertIn(last["display_kind"], ("trend", "held"))
        self.assertLess(abs((last["display_heading_deg"] - 90 + 180) % 360 - 180), 10)
        # A new track starts without a remembered direction; a still animal gets none.
        fresh = forecaster.update(observation(20, 5, 5, track="clip-2"), CAMERA)
        self.assertNotIn("display_heading_deg", fresh)
        still = MotionForecaster()
        rng = np.random.default_rng(1)
        outputs = [still.update(observation(t, 5 + rng.normal(0, .05), 5 + rng.normal(0, .05)), CAMERA) for t in np.arange(0, 8, .5)]
        self.assertTrue(all("display_heading_deg" not in r for r in outputs))

    def test_gap_and_identity_reset_history(self):
        forecaster = MotionForecaster()
        for d in sequence()[:10]:
            forecaster.update(d, CAMERA)
        result = forecaster.update(observation(10, 15, 5), CAMERA)
        self.assertEqual(result["status"], "insufficient_history")
        self.assertEqual(result["history_count"], 1)
        result = forecaster.update(observation(11, 16, 5, track="clip-2"), CAMERA)
        self.assertEqual(result["history_count"], 1)

    def test_invalid_and_duplicate_samples_never_predict(self):
        forecaster = MotionForecaster()
        for d in sequence()[:10]:
            forecaster.update(d, CAMERA)
        for overrides in [dict(E=float("nan")), dict(score=.2), dict(p_notanimal=.9), dict(track="")]:
            result = forecaster.update(observation(5, 10, 5, **overrides), CAMERA)
            self.assertEqual(result["status"], "invalid")
            self.assertEqual(result["points"], [])
        count = len(forecaster.history)
        self.assertEqual(forecaster.update(sequence()[9], CAMERA)["status"], "uncertain")
        self.assertEqual(len(forecaster.history), count)

    def test_short_history_and_uncertainty_growth(self):
        forecaster = MotionForecaster()
        self.assertEqual(forecaster.update(sequence()[0], CAMERA)["status"], "insufficient_history")
        for d in sequence()[1:]:
            result = forecaster.update(d, CAMERA)
        major = [p["sigma_major_m"] for p in result["points"]]
        self.assertTrue(all(b > a >= 3.1 for a, b in zip(major, major[1:])))
        json.dumps(result, allow_nan=False)

    def test_configuration_rejects_long_horizon(self):
        with self.assertRaises(ValueError):
            ForecastConfig(horizons_s=(60,))

    def test_sparse_sampling_motion_and_stop(self):
        for interval in (1, 2):
            forecaster = MotionForecaster()
            for t in range(0, 11, interval):
                result = forecaster.update(observation(t, 5 + t, 5), CAMERA)
            self.assertEqual(result["status"], "moving")
            for t in range(10 + interval, 10 + 2 * interval + 1, interval):
                result = forecaster.update(observation(t, 15, 5), CAMERA)
            self.assertNotEqual(result["status"], "moving")

    def test_turn_eventually_acquires_new_heading(self):
        forecaster = MotionForecaster()
        for t in range(21):
            result = forecaster.update(observation(t, 5 + min(t, 10), 5 + max(0, t - 10)), CAMERA)
        self.assertEqual(result["status"], "moving")
        self.assertLess(min(result["heading_deg"], 360 - result["heading_deg"]), 3)

    def test_long_horizons_are_damped_towards_current_position(self):
        forecaster = MotionForecaster()
        for t in range(0, 7):
            result = forecaster.update(observation(t, 5 + 0.5 * t, 5), CAMERA)
        ahead = {p["horizon_s"]: p["E"] - result["origin_E"] for p in result["points"]}
        self.assertGreater(ahead[5.0], ahead[1.0])
        self.assertLess(ahead[5.0] / 5.0, ahead[1.0] / 1.0)

    def test_motion_uncertainty_is_smaller_than_map_uncertainty(self):
        forecaster = MotionForecaster()
        for d in sequence():
            result = forecaster.update(d, CAMERA)
        for point in result["points"]:
            self.assertLess(point["motion_sigma_major_m"], point["sigma_major_m"])
            covariance = np.array(point["motion_covariance"])
            self.assertTrue(np.all(np.linalg.eigvalsh(covariance) > 0))

    def test_nonfinite_noise_weight_is_rejected(self):
        result = MotionForecaster().update(observation(0, 5, 5, w_ground=float("nan")), CAMERA)
        self.assertEqual(result["status"], "invalid")


if __name__ == "__main__":
    unittest.main()
