"""Guarding and reproducibility for common-plane simultaneous removal."""
import unittest

import numpy as np

from gs_background.ply import BASE, set_dc
from gs_background.group_surface import joint
from gs_background.repair import Footprint, Unsupported


def make():
    uv = np.linspace(-1.27,1.27,200)
    xy = np.stack(np.meshgrid(uv,uv), axis=2).reshape(-1,2)
    p = np.column_stack((xy,np.zeros(len(xy))))
    t = []
    for center in (-.39, .39):
        m = np.linalg.norm(xy - [center,0], axis=1) < .24
        t.append(m)
        p[m,2] = .23
        p[np.flatnonzero(m)[::8],2] = .02
    guard = (abs(xy[:,1]) < .024) & (abs(xy[:,0]-.12)<.015)
    data = np.zeros(len(p),dtype=[(k,"f4") for k in BASE])
    for i,k in enumerate("xyz"):
        data[k]=p[:,i]
        data["scale_"+str(i)]=np.log(.01)
    data["opacity"]=2
    data["rot_0"]=1
    set_dc(data,np.full_like(p,.33))
    return data,t,guard,Footprint.make([0.,0.,0.],[0.,0.,1.],1.)


class GroupTest(unittest.TestCase):
    def test_fixed_support_and_preserved_rows(self):
        rows,labels,guard,frame=make()
        before=rows.tobytes()
        for uniform in (False,True):
            c=joint(rows,labels,guard,frame,uniform=uniform)
            union=labels[0]|labels[1]
            result=c.compose(rows,union)
            self.assertEqual(before,rows.tobytes())
            self.assertFalse(guard[c.extra].any() or guard[c.edited].any())
            self.assertFalse((union|guard)[c.donor_ids].any())
            self.assertTrue(np.allclose(c.patch["z"],0))
            self.assertGreater(len(result),len(rows)-sum(union))
            self.assertEqual(result[:sum(~union)].tobytes(),rows[~union].tobytes())
            self.assertEqual(c.patch.tobytes(),joint(rows,labels,guard,frame,uniform=uniform).patch.tobytes())

    def test_overlapping_and_floating_groups_rejected(self):
        rows,labels,guard,frame=make()
        with self.assertRaises(Unsupported):
            joint(rows,[labels[0],labels[0]],guard,frame)
        with self.assertRaises(Unsupported):
            joint(rows,labels,guard|labels[1],frame)
        rows["z"][labels[0]]+=.51
        with self.assertRaises(Unsupported):
            joint(rows,labels,guard,frame)
