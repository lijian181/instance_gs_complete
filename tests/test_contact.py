import unittest

import numpy as np

from contact_candidate import estimate
from gs_background.repair import Unsupported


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
