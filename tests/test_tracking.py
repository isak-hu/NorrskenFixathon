"""Association regressions: these tests use identities only as test ground truth."""
import copy
import unittest

from pix2gps.pipeline import track


def detection(t, x, identity="animal", clip="clip", width=20, height=40, **extra):
    return dict(clip=clip, t=t, frame=int(t * 2), box=[x, 100, width, height],
                identity=identity, score=0.95, p_notanimal=0.01, **extra)


class TrackingTests(unittest.TestCase):
    def test_crossing_animals_keep_identity(self):
        # A nearest-last-position matcher swaps the animals after t=1.
        data = [d for t in (0, 0.5, 1, 1.5, 2)
                for d in (detection(t, 30 * t, "east"),
                          detection(t, 100 - 30 * t, "west"))]
        tracks = track(data)
        self.assertEqual(len(tracks), 2)
        self.assertTrue(all(len({d["identity"] for d in ds}) == 1 for ds in tracks.values()))
        self.assertEqual(sorted(len(ds) for ds in tracks.values()), [5, 5])

    def test_gap_expires_before_matching_without_intermediate_frames(self):
        data = [detection(0, 10), detection(0.5, 12), detection(20, 12)]
        tracks = track(data)
        self.assertEqual(len(tracks), 2)
        self.assertEqual(data[0]["track"], data[1]["track"])
        self.assertNotEqual(data[1]["track"], data[2]["track"])

    def test_short_occlusion_uses_velocity(self):
        data = [detection(t, 40 * t) for t in (0, 0.5, 1, 3)]
        self.assertEqual(len(track(data)), 1)

    def test_nonanimals_and_invalid_positions_cannot_poison_tracks(self):
        valid = [detection(0, 0), detection(1, 10)]
        rejected = [detection(0.5, 5) for _ in range(7)]
        rejected[0]["p_notanimal"] = 0.8
        rejected[1]["score"] = 0.5
        rejected[2]["box"][0] = float("nan")
        rejected[3]["box"][2] = 0
        rejected[4]["E"] = float("inf")
        rejected[5]["t"] = float("nan")
        rejected[6]["is_animal"] = False
        tracks = track(valid + rejected)
        self.assertEqual(len(tracks), 1)
        self.assertEqual(sum(map(len, tracks.values())), 2)
        self.assertTrue(all(d["track"] == "" for d in rejected))

    def test_clips_have_independent_identities(self):
        data = [detection(0, 0, clip="a"), detection(0.5, 10, clip="b")]
        self.assertEqual(len(track(data)), 2)
        self.assertEqual(data[0]["track"], "a-1")
        self.assertEqual(data[1]["track"], "b-1")

    def test_input_order_does_not_change_assignments(self):
        data = [detection(t, x + 5 * t, str(x)) for t in (0, 0.5, 1) for x in (0, 200)]
        shuffled = copy.deepcopy(list(reversed(data)))
        track(data)
        track(shuffled)
        key = lambda d: (d["t"], d["identity"])
        self.assertEqual({key(d): d["track"] for d in data},
                         {key(d): d["track"] for d in shuffled})

    def test_causal_prefix_assignments_are_unchanged_by_future(self):
        data = [detection(t, 20 * t) for t in (0, 0.5, 1, 1.5, 2)]
        prefix = copy.deepcopy(data[:3])
        track(data)
        track(prefix)
        self.assertEqual([d["track"] for d in data[:3]], [d["track"] for d in prefix])

    def test_implausible_size_or_spatial_jump_starts_new_track(self):
        for last in (detection(0.5, 0, width=100, height=200), detection(0.5, 1000)):
            data = [detection(0, 0), last]
            self.assertEqual(len(track(data)), 2)

    def test_empty_input_and_invalid_gap(self):
        self.assertEqual(track([]), {})
        for gap in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                track([], max_gap_s=gap)


if __name__ == "__main__":
    unittest.main()
