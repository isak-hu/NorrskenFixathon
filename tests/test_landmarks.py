import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from pix2gps import landmarks as LM


class HeadingPosteriorTest(unittest.TestCase):
    def setUp(self):
        self.yaws = np.arange(70, 110.01, 0.25)

    def test_buildings_pull_heading_to_the_matching_yaw(self):
        # Two detections whose relative bearings match two buildings only if the heading is 86 degrees.
        detections = [dict(rel_bearing=20.0, contrast=60), dict(rel_bearing=-10.0, contrast=60)]
        buildings = [dict(lo=105.5, hi=106.5), dict(lo=75.5, hi=76.5)]
        ll = LM.building_loglik(self.yaws, detections, buildings)
        flat_edge = np.ones_like(self.yaws)
        mean, sd, p = LM.heading_posterior(90.0, self.yaws, ll, flat_edge)
        self.assertAlmostEqual(mean, 86.0, delta=1.0)
        self.assertLess(sd, LM.PRIOR_SD_DEG)
        self.assertAlmostEqual(p.sum(), 1.0)

    def test_without_evidence_the_prior_is_returned(self):
        mean, sd, _ = LM.heading_posterior(90.0, self.yaws, np.zeros_like(self.yaws), np.ones_like(self.yaws))
        self.assertAlmostEqual(mean, 90.0, delta=0.2)
        self.assertGreater(sd, 8.0)  # the truncated 10 degree prior

    def test_low_contrast_detections_carry_no_weight(self):
        ll = LM.building_loglik(self.yaws, [dict(rel_bearing=0.0, contrast=20)], [dict(lo=99, hi=101)])
        self.assertTrue(np.allclose(ll, 0))


class CalibratedHeadingTest(unittest.TestCase):
    def _with_file(self, result):
        folder = tempfile.mkdtemp()
        path = os.path.join(folder, "landmarks_{cam}.json")
        if result is not None:
            with mock.patch.object(LM, "OUT", path):
                LM.save("x", result)
        return mock.patch.object(LM, "OUT", path)

    def test_missing_file_keeps_installer_heading(self):
        with self._with_file(None):
            self.assertEqual(LM.calibrated_heading("x", 174), (174.0, 8.0, "installer"))

    def test_not_applied_keeps_installer_heading(self):
        with self._with_file(dict(applied=False, heading_deg=80.0, heading_sd_deg=6.0)):
            self.assertEqual(LM.calibrated_heading("x", 90)[2], "installer")

    def test_applied_uses_landmark_heading(self):
        with self._with_file(dict(applied=True, heading_deg=86.0, heading_sd_deg=3.3)):
            self.assertEqual(LM.calibrated_heading("x", 90), (86.0, 3.3, "landmarks"))


if __name__ == "__main__":
    unittest.main()
