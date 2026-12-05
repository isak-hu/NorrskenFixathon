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
            self.assertAlmostEqual(result["heading_deg"], expected, places=5)
            for point in result["points"]:
                self.assertAlmostEqual(point["E"], d["E"] + velocity[0] * point["horizon_s"], places=5)
                self.assertAlmostEqual(point["N"], d["N"] + velocity[1] * point["horizon_s"], places=5)

    def test_stationary_jitter_has_no_arrow(self):
        rng = np.random.default_rng(42)
        forecaster = MotionForecaster()
        for t in np.arange(0, 15, 0.5):
            result = forecaster.update(observation(t, 5 + rng.normal(0, .04), 5 + rng.normal(0, .04)), CAMERA)
        self.assertEqual(result["status"], "stationary")
        self.assertIsNone(result["heading_deg"])
        self.assertEqual(result["points"], [])

    def test_future_cannot_change_existing_forecasts(self):
        observations = sequence()
        prefix = predict_detections(observations[:10], {"cam": CAMERA})["predictions"]
        observations[-1]["E"] = 10000
        full = predict_detections(observations, {"cam": CAMERA})["predictions"]
        self.assertEqual(prefix, full[:10])

    def test_outlier_abstains_then_recovers(self):
        forecaster = MotionForecaster()
        for d in sequence()[:14]:
            forecaster.update(d, CAMERA)
        result = forecaster.update(observation(7, 80, -40), CAMERA)
        self.assertEqual(result["status"], "uncertain")
        for d in sequence()[15:]:
            result = forecaster.update(d, CAMERA)
        self.assertEqual(result["status"], "moving")
        self.assertLess(abs(result["heading_deg"] - 90), 10)

    def test_stop_suppresses_old_direction(self):
        forecaster = MotionForecaster()
        results = [forecaster.update(d, CAMERA) for d in sequence(stop=5)]
        self.assertTrue(any(r["status"] == "moving" for r in results[:11]))
        self.assertNotEqual(results[14]["status"], "moving")
        self.assertNotEqual(results[-1]["status"], "moving")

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
        self.assertLess(min(result["heading_deg"], 360 - result["heading_deg"]), 1)

    def test_nonfinite_noise_weight_is_rejected(self):
        result = MotionForecaster().update(observation(0, 5, 5, w_ground=float("nan")), CAMERA)
        self.assertEqual(result["status"], "invalid")


if __name__ == "__main__":
    unittest.main()
