import unittest

from viewer_data import behaviour_label, sahib_prediction

to_ll = lambda e, n: (59.0 + n / 111320, 17.0 + e / 57000)


def motion(**kw):
    mo = dict(state=[0.1, 0.2, 0.7], moving=True, E_f=0.0, N_f=0.0, speed=0.5, heading=90, p_walk=0.9,
              facing=80, facing_R=0.9, mean=[[0.75 * (j + 1), 0.0] for j in range(10)], zone=[[0, 0], [1, 0], [0, 1]])
    mo.update(kw)
    return mo


class SahibPredictionTests(unittest.TestCase):
    def test_walking_animal_gets_walking_direction_and_whole_second_path(self):
        p = sahib_prediction(motion(), None, 59.0, to_ll)
        self.assertEqual((p['status'], p['display_kind'], p['display_heading_deg']), ('moving', 'confirmed', 90.0))
        self.assertEqual([q['horizon_s'] for q in p['points']], [float(h) for h in range(1, 11)])
        # 0.75 m per 1.5 s step -> 0.5 m after 1 s, interpolated from the filtered position
        self.assertAlmostEqual((p['points'][0]['lon'] - 17.0) * 57000, 0.5, places=3)

    def test_still_animal_shows_body_direction_then_holds_it(self):
        p = sahib_prediction(motion(moving=False, state=[0.8, 0.1, 0.1]), None, 59.0, to_ll)
        self.assertEqual((p['status'], p['display_kind'], p['display_heading_deg'], p['points']), ('stationary', 'facing', 80.0, []))
        q = sahib_prediction(motion(moving=False, facing=None), (80.0, 59.0), 59.0, to_ll)
        self.assertEqual((q['display_kind'], q['display_heading_deg']), ('held', 80.0))
        none = sahib_prediction(motion(moving=False, facing_R=0.2), None, 59.0, to_ll)
        self.assertNotIn('display_heading_deg', none)

    def test_behaviour_label(self):
        self.assertEqual(behaviour_label(motion(state=[0.6, 0.3, 0.1])), dict(state='grazing', p=0.6))
        self.assertIsNone(behaviour_label(None))



class CameraOverlayTests(unittest.TestCase):
    def test_camera_overlay_shapes(self):
        from viewer_data import camera_overlay
        g = lambda e, n: (round(0.5 + e / 100, 4), round(0.5 - n / 100, 4))  # toy ground -> image mapping
        mo = dict(moving=True, E_f=0.0, N_f=10.0, mean=[[1.5, 10.0], [3.0, 10.0]], zone=[[0, 9], [2, 9], [2, 11]])
        ov = camera_overlay(g, 0.0, 10.0, 10.0, 0.0, 1.0, 0.5, mo)
        assert set(ov) == {'arc', 'ell', 'path', 'zone'}
        assert ov['path'][0][0] == g(0.0, 10.0)                      # path starts at the animal
        assert ov['zone'][0][0] == ov['zone'][0][-1]                 # zone is closed
        still = camera_overlay(g, 0.0, 10.0, 10.0, 0.0, None, None, dict(moving=False, E_f=0, N_f=10, mean=[], zone=[]))
        assert set(still) == {'arc'}


if __name__ == '__main__':
    unittest.main()
