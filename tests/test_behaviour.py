"""Behaviour layer: runs the self-checks in pix2gps/kalman.py and pix2gps/behaviour.py (synthetic tracks, no data needed)."""
import runpy
import unittest


class SelfChecks(unittest.TestCase):
    def test_kalman_recovers_velocity_and_smooths(self):
        runpy.run_module("pix2gps.kalman", run_name="__main__")

    def test_behaviour_switches_state_and_samples_futures(self):
        runpy.run_module("pix2gps.behaviour", run_name="__main__")


if __name__ == "__main__":
    unittest.main()
