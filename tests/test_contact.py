import unittest

import numpy as np

from contact_candidate import estimate
from gs_background.repair import Footprint, Unsupported
from residual_candidates import residuals


class ContactTest(unittest.TestCase):
    def setUp(self):
        grid = np.linspace(-2.2, 2.2, 96)
        u, v = np.meshgrid(grid, grid)
        xy = np.column_stack((u.ravel(), v.ravel()))
        xy = xy[np.linalg.norm(xy, axis=1) > .57]
        floor = np.column_stack((xy, np.zeros(len(xy))))
        a, h = np.meshgrid(np.linspace(0, 2*np.pi, 90, endpoint=False),
                           np.linspace(0, 1.8, 30))
        side = np.column_stack((.55*np.cos(a.ravel()), .55*np.sin(a.ravel()), h.ravel()))
        p = np.vstack((floor, side))
        self.obj = np.arange(len(p)) >= len(floor)
        self.rows = np.zeros(len(p), dtype=[(n,'f4') for n in ['x','y','z','opacity']])
        for k, n in enumerate('xyz'):
            self.rows[n] = p[:, k]
        self.rows["opacity"] = 3.

    def test_confirmed_plane(self):
        c = estimate(self.rows, self.obj, ~self.obj)
        self.assertTrue(c["review_required"])
        self.assertEqual(c["sectors"],12)
        self.assertAlmostEqual(c["radius"],.55, places=3)
        np.testing.assert_allclose(c["normal"],[0,0,1],atol=1e-6)
        np.testing.assert_allclose(c["center"],[0,0,0],atol=1e-6)

    def test_no_support(self):
        with self.assertRaises(Unsupported):
            estimate(self.rows, self.obj, self.obj)

    def test_explicit_envelope_preserves_neighbors_and_plane(self):
        arr = np.concatenate((self.rows, self.rows[:4]))
        arr["x"][-4:] = [0, .05, .90, 0]
        arr["y"][-4:] = 0
        arr["z"][-4:] = [.85, .86, .85, 0]
        original = arr.tobytes()
        member = np.r_[self.obj, np.zeros(4, bool)]
        keep = np.zeros(len(arr), bool)
        keep[-3] = True
        f = Footprint.make([0,0,0], [0,0,1], .55)
        ids, report = residuals(arr, member, f, keep, envelope=True)
        np.testing.assert_array_equal(ids, [len(self.rows)])
        self.assertTrue(report["requires_review"])
        self.assertEqual(arr.tobytes(), original)

    def test_residual_protection_and_plane_intersection(self):
        fmt = self.rows.dtype.descr + [(prefix+str(i), "f4") for prefix, count in
                                      [("rot_", 4), ("scale_", 3)] for i in range(count)]
        arr = np.zeros(len(self.rows)+4, dtype=fmt)
        for k in self.rows.dtype.names:
            arr[k][:-4] = self.rows[k]
        arr["rot_0"] = 1
        arr["opacity"] = 3
        for i in range(3):
            arr["scale_"+str(i)] = np.log(.009)
        arr["x"][-4:] = .55
        arr["z"][-4:] = [.91, .91, .015, .91]
        arr["scale_2"][-1] = np.log(.6)
        member = np.r_[self.obj, np.zeros(4, bool)]
        keep = np.zeros(len(arr), bool)
        keep[-3] = True
        f = Footprint.make([0,0,0], [0,0,1], .55)
        ids, _ = residuals(arr, member, f, keep)
        np.testing.assert_array_equal(ids, [len(self.rows)])
        with self.assertRaises(ValueError):
            residuals(arr, member, f, member)
