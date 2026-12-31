import argparse
import tempfile
from pathlib import Path
import unittest

import numpy as np

from gs_background.__main__ import apply, mask
from gs_background.experiment import _damage, _local_frame, benchmark
from gs_background.ply import BASE, dc, load, save, set_dc, xyz
from gs_background.probe import render
from gs_background.repair import Footprint, Unsupported, forbidden, repair


def inclined_slab():
    grid = np.arange(-24, 25) / 5.5
    u, v = np.meshgrid(grid, grid)
    uv = np.column_stack((u.ravel(), v.ravel()))
    f = Footprint.make([.5, -.3, 2.5], [.35, -.16, 1.], .13)
    pos = (uv @ f.axes[:, :2].T)*f.radius+f.center
    arr = np.zeros(len(uv), dtype=[(name, '<f4') for name in
                                  BASE + [f'f_rest_{k}' for k in range(45)]])
    for i, name in enumerate('xyz'):
        arr[name] = pos[:, i]
        arr["scale_"+str(i)] = np.log(.016)
    arr["opacity"] = 2.
    arr["rot_0"] = 1.
    arr["f_rest_3"] = .07
    set_dc(arr, np.full_like(pos, .7))
    return arr, f


class BackgroundTest(unittest.TestCase):
    def setUp(self):
        self.ref, self.frame = inclined_slab()
        self.disks = [(-1., .15, .25)]
        self.damaged, self.keep, self.tinted = _damage(self.ref, self.frame, self.disks)

    def test_controls_and_quantified_dc_repair(self):
        original = self.damaged.copy()
        result = repair(self.damaged, self.frame, clean=True, protect=self.disks)
        self.assertTrue(np.array_equal(self.damaged, original))
        self.assertGreater(len(result.patch), 30)
        self.assertGreater(len(result.edited_rows), 2)
        self.assertTrue(self.tinted[result.edited_rows].all())
        reference = dc(self.ref[self.keep])
        self.assertLess(np.mean(abs(dc(result.background)-reference)),
                        np.mean(abs(dc(original)-reference)))
        for name in original.dtype.names:
            if not name.startswith("f_dc"):
                self.assertTrue(np.array_equal(result.background[name], original[name]))
        shadow_free = repair(self.ref[self.keep], self.frame, clean=True, protect=self.disks)
        self.assertEqual(len(shadow_free.edited_rows), 0)
        points = self.frame.project(xyz(result.patch))
        self.assertLess(abs(points[:, 2]).max(), 1e-4)
        self.assertFalse(forbidden(points[:, :2], self.disks).any())
        self.assertTrue(np.all(result.patch["f_rest_3"] == self.ref["f_rest_3"][0]))
        self.assertTrue(np.all(result.patch["opacity"] == self.ref["opacity"][0]))

    def test_texture_transfer_and_coverage(self):
        result = repair(self.damaged, self.frame)
        self.assertEqual(result.background.tobytes(), self.damaged.tobytes())
        for angle in [0, 35, -35]:
            _, a, _, r = render(self.damaged, self.frame, angle, 48)
            _, b, _, _ = render(np.concatenate([self.damaged, result.patch]), self.frame, angle, 48)
            self.assertGreater(b[r < .7].mean(), a[r < .7].mean() + .5)

    def test_missing_context_and_protection_reject(self):
        p = self.frame.project(xyz(self.damaged))
        with self.assertRaises(Unsupported):
            repair(self.damaged[p[:, 0] < 0], self.frame)
        with self.assertRaises(Unsupported):
            repair(self.damaged, self.frame, protect=[(0, 0, 1.1)])
        with self.assertRaises(ValueError):
            Footprint.make([0]*3, [0]*3, 1.)

    def test_recenter_and_ignore_core_in_local_plane(self):
        true = self.frame
        coarse = Footprint.make(true.center + .44*true.radius*true.axes[:, 2],
                                true.axes[:, 2] + .22*true.axes[:, 0], true.radius)
        points = xyz(self.ref)
        refined = _local_frame(coarse, points, np.random.default_rng(44))
        self.assertIsNotNone(refined)
        self.assertLess(np.max(abs(refined.project(points)[:, 2])), .001)
        # Changing every held-out point's height does not affect the fit.
        mutated = points.copy()
        p = refined.project(points)
        mutated[np.linalg.norm(p[:, :2], axis=1) < 1] += 5*coarse.axes[:, 2]
        second = _local_frame(coarse, mutated, np.random.default_rng(44))
        np.testing.assert_allclose(refined.axes, second.axes, atol=1e-7)
        np.testing.assert_allclose(refined.center, second.center, atol=1e-7)

    def test_roundtrip_and_bad_ply(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/"sample.ply"
            save(p, self.ref)
            self.assertEqual(load(p).tobytes(), self.ref.tobytes())
            with self.assertRaises(FileExistsError):
                save(p, self.ref)
            p.write_bytes(p.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                load(p)
            nodata = self.ref.copy()
            nodata["x"][0] = np.nan
            with self.assertRaises(ValueError):
                save(Path(folder)/"nan.ply", nodata)

    def test_independent_full_export(self):
        with tempfile.TemporaryDirectory() as folder:
            dst = Path(folder)
            ids = dst/"indices.npy"
            np.save(ids, np.flatnonzero(~self.keep))
            args = argparse.Namespace(center=self.frame.center, normal=self.frame.axes[:, 2],
                                      radius=self.frame.radius, rows=ids, mode="patch",
                                      clean_rim=False, protect=self.disks, out=dst)
            meta = apply(self.ref, args)
            after = load(dst/"background.ply")
            self.assertEqual(len(after), meta["output_count"])
            self.assertEqual(self.ref[self.keep].tobytes(), after[:self.keep.sum()].tobytes())
            with np.load(dst/"edits.npz") as changes:
                self.assertTrue(self.keep[changes["donor_ids"]].all())
            np.save(ids, np.array([-2]))
            with self.assertRaises(ValueError):
                mask(ids, len(self.ref))

    def test_experiment_disjointness(self):
        with tempfile.TemporaryDirectory() as folder:
            report = benchmark(self.ref, 11, 1, Path(folder))
            self.assertEqual(report["measured"], 1)
            path = Path(folder)/"case_00"
            with np.load(path/"provenance.npz") as record:
                self.assertFalse(np.intersect1d(record["donors"], record["held_out"]).size)
                self.assertFalse(np.intersect1d(record["observed"], record["held_out"]).size)
                self.assertGreater(len(record["donors"]), 5)
                self.assertEqual(len(load(path/"patch.ply")), len(record["donors"]))
            self.assertEqual(len(load(path/"observed_slab.ply"))+report["cases"][0]["held_out"],
                             len(load(path/"reference_slab.ply")))


if __name__ == "__main__":
    unittest.main()
