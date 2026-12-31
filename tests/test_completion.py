"""Run from the project root with python -m unittest discover -s tests -v."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

from object_completion.completion import complete, Region
from object_completion.evaluate import cut, render, geometry
from object_completion.ply import DC, ROT, SCALE, XYZ, matrix, read, reflect, write, xyz
from object_completion.__main__ import run
from object_completion.guard import soft_guard


def fixture():
    names = XYZ + DC + [f"f_rest_{i}" for i in range(45)] + ["opacity"] + SCALE + ROT
    rows = np.zeros(2 * 21**2, dtype=[(k, "<f4") for k in names])
    rows["x"], rows["y"], rows["z"] = np.indices((21, 21, 2)).reshape(3, -1)
    rows["z"] = rows["z"] * 12 - 6
    rows["opacity"] = 3
    rows["rot_0"] = 1
    rows["f_dc_1"] = rows["y"] / 12 - 1
    rows["f_rest_1"] = 0.5
    rows["f_rest_2"] = 0.25
    rows["scale_0"], rows["scale_1"], rows["scale_2"] = -0.7, -0.3, -2.0
    return rows


class Tests(unittest.TestCase):
    def setUp(self):
        self.full = fixture()
        self.roi = Region("z+", 0., (6., 6.), (14., 14.))
        self.hidden = self.roi.contains(xyz(self.full))
        self.partial = self.full[~self.hidden]

    def test_plane_completion_and_preservation(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            _, patch, donors, info = complete(self.partial, self.roi)
            self.assertEqual(info["method"], "mirror")
            self.assertEqual(len(patch), int(self.hidden.sum()))
            self.assertTrue((self.partial["z"][donors] < 0).all())
            result = geometry(self.full[self.hidden], self.partial, patch, info["spacing"])
            self.assertEqual(result["patch_chamfer_l1_spacing"], 0.)
            self.assertEqual(result["patch_f1_2s"], 1.)
            run(self.partial, self.roi, folder)
            out = read(folder / "completed.ply")
            self.assertEqual(out[:len(self.partial)].tobytes(), self.partial.tobytes())
            self.assertEqual(read(folder / "patch.ply").tobytes(), patch.tobytes())

    def test_held_attributes_never_reach_repair(self):
        region, hidden = cut(self.full, "z+", 0.38)
        other = self.full.copy()
        other["f_dc_1"][hidden] = 90
        other["opacity"][hidden] = -20
        a = complete(self.full[~hidden], region)[1]
        b = complete(other[~hidden], region)[1]
        self.assertGreater(len(a), 0)
        self.assertEqual(a.tobytes(), b.tobytes())

    def test_reflection_covariance_and_sh(self):
        rows = self.full[:1].copy()
        for k, v in zip(ROT, [0.71, -0.31, 0.52, 0.26]):
            rows[k] = v
        def covariance(vertices):
            r = Rotation.from_quat(matrix(vertices, ROT)[:, [1, 2, 3, 0]]).as_matrix()[0]
            return r @ np.diag(np.exp(2 * matrix(vertices, SCALE)[0])) @ r.T
        for axis in range(3):
            moved = reflect(rows, axis, 0.)
            s = np.eye(3)
            s[axis, axis] *= -1
            np.testing.assert_allclose(covariance(moved), s @ covariance(rows) @ s)
            np.testing.assert_array_equal(reflect(moved, axis, 0.), rows)
        self.assertEqual(reflect(rows, 2, 0.)["f_rest_1"][0], -0.5)
        self.assertEqual(reflect(rows, 0, 0.)["f_rest_2"][0], -0.25)

    def test_protected_region(self):
        protected = [[5, 5, 1, 15, 15, 10]]
        mirror, patch, _, info = complete(self.partial, self.roi, protected)
        self.assertEqual((len(mirror), len(patch)), (0, 0))
        self.assertEqual(info["method"], "abstain")

    def test_preservation_is_not_only_byte_equality(self):
        bounds = np.quantile(xyz(self.full), [0, 1], axis=0)
        front = render(self.full, bounds, self.roi, 96)
        corrupt = self.full[self.hidden].copy()
        corrupt["z"] += 5
        corrupt["f_dc_0"] += 2
        occluded = render(np.concatenate((self.full, corrupt)), bounds, self.roi, 96)
        self.assertGreater(np.max(np.abs(front - occluded)), 0.25)

    def test_io_and_bad_indices(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "raw.ply"
            write(path, self.full)
            np.save(folder / "idx.npy", np.array([4, 7, 9]))
            np.testing.assert_array_equal(read(path, folder / "idx.npy"), self.full[[4, 7, 9]])
            np.save(folder / "idx.npy", np.array([4, 4]))
            with self.assertRaises(ValueError):
                read(path, folder / "idx.npy")
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                read(path)

    def test_guard_changes_only_opacity_and_no_truth(self):
        partial = self.partial.copy()
        partial["opacity"] = -2.
        baseline = self.full[self.hidden].copy()
        guarded, factors = soft_guard(partial, baseline, self.roi)
        self.assertTrue(np.all(factors >= 0.25))
        self.assertTrue(np.any(factors < 1))
        self.assertTrue(np.all(guarded["opacity"] <= baseline["opacity"]))
        for key in baseline.dtype.names:
            if key != "opacity":
                np.testing.assert_array_equal(guarded[key], baseline[key])
        control, _ = soft_guard(partial, baseline, self.roi, strength=0.)
        self.assertEqual(control.tobytes(), baseline.tobytes())
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            run(partial, self.roi, folder, guard=True)
            result = read(folder / "guarded.ply")
            self.assertEqual(result[:len(partial)].tobytes(), partial.tobytes())

    def test_no_observed_back_or_no_patch(self):
        patch = self.full[self.hidden]
        opposite_unknown = self.partial[self.partial["z"] > 0]
        untouched, _ = soft_guard(opposite_unknown, patch, self.roi)
        self.assertEqual(untouched.tobytes(), patch.tobytes())
        empty, _ = soft_guard(self.partial, patch[:0], self.roi)
        self.assertEqual(len(empty), 0)


if __name__ == "__main__":
    unittest.main()
