import json
import unittest

from evaluate_predictions import evaluate


def position(t, e, n=0, clip="clip", track="one", animal=True):
    return {"clip": clip, "cam": "013", "track": track, "t": t, "E": e,
            "N": n, "frame": int(t * 2), "is_animal": animal}


def prediction(t, e=None, n=0, status="moving", clip="clip", track="one", horizon=1):
    return {"clip": clip, "track": track, "t": t, "status": status,
            "points": [] if e is None else [{"horizon_s": horizon, "E": e, "N": n}]}


def document(*predictions, horizons=(1,)):
    return {"model": "test", "horizons_s": list(horizons), "predictions": list(predictions)}


class EvaluationTests(unittest.TestCase):
    def test_forecast_and_persistence_use_identical_pairs(self):
        rows = [position(0, 0), position(1, 2), position(2, 20)]
        data = document(prediction(0, 2), prediction(1, status="uncertain"))
        result = evaluate(rows, data)
        m = result["by_horizon_s"]["1"]
        self.assertEqual(m["evaluated_pairs"], 1)
        self.assertEqual(m["eligible_origin_target_pairs"], 2)
        self.assertEqual(m["coverage"], 0.5)
        self.assertEqual(m["forecast_mean_error_m"], 0)
        self.assertEqual(m["persistence_mean_error_m"], 2)
        self.assertEqual(m["direction_mean_error_deg"], 0)
        self.assertEqual(result["status_counts"], {"moving": 1, "uncertain": 1, "missing_prediction": 1})

    def test_never_interpolates_missing_timestamps_or_crosses_tracks(self):
        rows = [position(0, 0), position(0.9, 1), position(1.1, 2),
                position(1, 30, track="two"), position(1, 40, clip="different")]
        m = evaluate(rows, document(prediction(0, 1)))["by_horizon_s"]["1"]
        self.assertEqual(m["eligible_origin_target_pairs"], 0)
        self.assertEqual(m["evaluated_pairs"], 0)
        self.assertIsNone(m["forecast_mean_error_m"])

    def test_direction_threshold_and_wraparound(self):
        # A small true displacement is excluded even when the predicted heading is wrong.
        small = evaluate([position(0, 0), position(1, 0.5)], document(prediction(0, -1)))
        self.assertEqual(small["by_horizon_s"]["1"]["direction_pairs"], 0)
        # Vectors straddling compass north are close, not 358 degrees apart.
        wrap = evaluate([position(0, 0), position(1, -0.02, 2)], document(prediction(0, 0.02, 2)))
        self.assertLess(wrap["by_horizon_s"]["1"]["direction_mean_error_deg"], 2)

    def test_invalid_or_nonanimal_positions_are_excluded(self):
        rows = [position(0, 0), position(1, 1), position(2, float("nan")),
                position(3, 3, animal=False), position(4, 4, track="")]
        result = evaluate(rows, document(prediction(0, float("inf"))))
        m = result["by_horizon_s"]["1"]
        self.assertEqual(result["valid_animal_origins"], 2)
        self.assertEqual(m["unscored_eligible_pairs_by_status"], {"invalid_forecast": 1})
        json.dumps(result, allow_nan=False)

    def test_duplicate_identity_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate observation"):
            evaluate([position(0, 0), position(0, 10)], document())
        with self.assertRaisesRegex(ValueError, "Duplicate prediction"):
            evaluate([position(0, 0)], document(prediction(0, 1), prediction(0, 2)))

    def test_offset_ranges_score_true_offsets_and_fall_back_to_persistence(self):
        rows = [position(0, 0), position(2, 2), position(4, 4)]
        first = {"clip": "clip", "track": "one", "t": 0, "status": "moving", "heading_deg": 90,
                 "points": [{"horizon_s": 2, "E": 2, "N": 0, "motion_covariance": [[1, 0], [0, 1]]}]}
        result = evaluate(rows, {"horizons_s": [2, 4], "predictions": [first]})["by_offset_range"]
        short = result["1.5-3"]
        # Pairs 0->2 (forecast, exact) and 2->4 (no forecast: persistence error 2 m).
        self.assertEqual(short["pairs"], 2)
        self.assertEqual(short["forecast_coverage"], 0.5)
        self.assertEqual(short["system_mean_error_m"], 1)
        self.assertEqual(short["persistence_mean_error_m"], 2)
        self.assertEqual(short["inside_motion_1sigma_fraction"], 1)
        self.assertEqual(short["direction_median_error_deg"], 0)
        self.assertEqual(result["3-5"]["pairs"], 1)
        json.dumps(result, allow_nan=False)

    def test_exact_timestamp_tolerance_and_empty_inputs(self):
        result = evaluate([position(0, 0), position(1.0000001, 1)], document(prediction(0, 1)))
        self.assertEqual(result["by_horizon_s"]["1"]["evaluated_pairs"], 1)
        empty = evaluate([], document())
        self.assertEqual(empty["valid_animal_origins"], 0)
        self.assertEqual(empty["status_rates"], {})
        json.dumps(empty, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
