"""Check denominators, paired comparisons and repeated inputs."""
import unittest
from object_completion.report import aggregate


def case(side, render=True):
    out = {
        "status": "ok", "side": side, "completion_ms": 2.0, "preserved_rows_exact": True,
        "geometry": {k: {"added": n, "patch_f1_2s": f,
                         "held_to_reconstruction_mean_spacing": d}
                     for k, n, f, d in (("partial", 0, 0., 4.), ("mirror", 4, 0.7, 1.5),
                                        ("selected", 5, 0.8, 1.0))},
    }
    if render:
        out["render"] = {
            view: {k: {"rgb_mae": d, "alpha_mae": d} for k, d in zip(
                ("partial", "mirror", "selected"), errors)}
            for view, errors in (("cut", (0.2, 0.1, 0.08)), ("reverse", (0.0, 0.02, 0.01)))
        }
    return out


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.item = {"input_hash": "a", "fraction": 0.38, "shift": [0, 0], "render_size": 160,
                     "cases": [case("x+"), case("z-", False),
                               {"status": "insufficient_points", "side": "z+"}]}

    def test_appearance_and_geometry_have_different_counts(self):
        report = aggregate([self.item])
        self.assertTrue(report["known_rows_unchanged"])
        self.assertEqual(report["valid_cuts"], 2)
        self.assertEqual(report["by_side"]["z+"]["held_error"]["n"], 0)
        self.assertEqual(report["by_side"]["z-"]["cut_rgb_mae"]["n"], 0)
        self.assertEqual(report["cut_rgb_mae"]["n"], 1)
        self.assertEqual(report["patch_f1_vs_mirror"]["improved"], 2)
        self.assertEqual(report["reverse_rgb_mae_vs_partial"]["worse"], 1)
        self.assertEqual(report["reverse_rgb_mae_vs_mirror"]["improved"], 1)

    def test_duplicate_inputs_rejected(self):
        with self.assertRaises(ValueError):
            aggregate([self.item, self.item])

    def test_guard_tradeoff_counts(self):
        for variant in self.item["cases"][:2]:
            variant["geometry"]["guarded"] = variant["geometry"]["selected"]
            variant["guard_ms"] = 1.5
            if "render" in variant:
                for view in ("cut", "reverse"):
                    variant["render"][view]["guarded"] = {"rgb_mae": 0.05, "alpha_mae": 0.02}
        report = aggregate([self.item])
        self.assertEqual(report["median_guarded_ms"], 3.5)
        self.assertEqual(report["guarded_vs_selected_cut_rgb_mae"]["improved"], 1)
        self.assertEqual(report["guarded_vs_selected_reverse_rgb_mae"]["worse"], 1)
