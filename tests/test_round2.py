"""Synthetic invariants only. The benchmark is run separately on real data."""
import contextlib
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from gs_background.ply import BASE, dc, set_dc, xyz, save
from gs_background.repair import Footprint, Unsupported
from gs_background.round2 import Scene, propose, repair_controlled, split_islands
from gs_background.review_labels import main as label_main


def slab():
    x, y = np.meshgrid(np.linspace(-4,4,141), np.linspace(-4,4,141))
    points = np.column_stack((x.ravel(), y.ravel()))
    inner = np.linalg.norm(points, axis=1)<.9
    empty = np.linalg.norm(points, axis=1)>.95
    plane = np.column_stack((points[empty], np.zeros(empty.sum())))
    top = np.column_stack((points[inner], np.full(inner.sum(), .95)))
    side = top[np.linalg.norm(top[:,:2],axis=1)>.82].copy()
    side[:,2] = np.linspace(0,.92,len(side))
    body = np.concatenate((top, side))
    loose = body[:50].copy()
    loose[:,2] -= .11
    # Three known surface splats behind the object: one clean, one contaminated,
    # and another contaminated but protected.
    dirty = np.array([[.29,0.,0.],[-.43,0.,0.],[.05,-.27,0.]])
    source = np.concatenate((plane,body,loose,dirty))
    rot = Rotation.from_rotvec([.34, .21, .92])
    arr = np.zeros(len(source),dtype=[(k,"f4") for k in BASE])
    for j,k in enumerate("xyz"):
        arr[k] = rot.apply(source)[:,j]
        arr["scale_"+str(j)] = np.log(.05)
    arr['opacity']=1.25
    arr["rot_0"]=1.
    colors = np.tile(np.array([.34,.65,.27]), (len(arr),1))
    colors[len(plane):] = [.21,.43,.81]
    colors[-3] = colors[0]
    set_dc(arr,colors)
    member = np.zeros(len(arr),bool)
    member[len(plane):len(plane)+len(body)] = True
    guard = np.zeros_like(member)
    guard[-1] = True
    return arr, member, guard, rot


class Round2(unittest.TestCase):
    def test_component_review_is_separate_and_preserves_union(self):
        rows,members,_,rot = slab()
        second = rows.copy()
        for k,axis in enumerate("xyz"):
            second[axis] += rot.apply([3,0,0])[k]
        both = np.concatenate([rows,second])
        empty = np.zeros_like(members)
        a,b = np.r_[members,empty],np.r_[empty,members]
        source = a.copy()
        source[np.flatnonzero(a)[::8]] = False
        other = (a|b)&~source
        start = source.copy()
        context = Scene(both,a|b)
        masks,info = split_islands(context,{"a":source,"b":other})
        self.assertTrue(np.array_equal(source,start))
        self.assertGreater(info["reassigned"],0)
        self.assertTrue(np.array_equal(masks["a"]|masks["b"],a|b))
        self.assertFalse((masks["a"]&masks["b"]).any())
        self.assertTrue(np.array_equal(a,masks["a"]))
        self.assertTrue(np.array_equal(b,masks["b"]))
        with self.assertRaises(ValueError):
            split_islands(context,{"a":source,"b":a|b})

    def test_inclined_plane_and_protection(self):
        rows, members, guard, rot = slab()
        before = rows.tobytes()
        world = Scene(rows, members | guard)
        result = propose(world, members, guard)
        self.assertTrue(result.info["review_required"])
        self.assertGreater(np.dot(rot.apply([0,0,1]),result.info["normal"]),.999)
        self.assertGreater(len(result.patch),25)
        self.assertFalse((members|guard)[result.donor_ids].any())
        self.assertFalse(guard[result.edited].any())
        self.assertFalse(guard[result.extra].any())
        self.assertGreater(len(result.extra),0)
        self.assertIn(len(rows)-2, result.edited)
        self.assertNotIn(len(rows)-3, result.edited)
        self.assertLess(np.linalg.norm(dc(result.recolored)[0]-dc(rows[:1])[0]),.09)
        candidate = result.compose(rows,members)
        self.assertEqual(len(candidate),len(rows)-members.sum()-len(result.extra)+len(result.patch))
        self.assertEqual(rows.tobytes(),before)
        self.assertEqual(candidate[-len(result.patch)-1].tobytes(), rows[-1].tobytes())
        self.assertLess(abs(rot.inv().apply(xyz(result.patch))[:,2]).max(),1e-5)

    def test_ambiguous_input(self):
        rows,members,guard,_ = slab()
        with self.assertRaises(ValueError):
            propose(Scene(rows,guard),members)
        with self.assertRaises(ValueError):
            propose(Scene(rows,members),members,members)
        with self.assertRaises(Unsupported):
            propose(Scene(rows,members,support=members),members)

    def test_floating_member(self):
        rows, members, guard, rot = slab()
        for j,k in enumerate("xyz"):
            rows[k][members] += rot.apply([0,0,3])[j]
        with self.assertRaises(Unsupported):
            propose(Scene(rows,members),members)

    def test_preserved_controlled_geometry(self):
        rows,members,guard,rot=slab()
        p=rot.inv().apply(xyz(rows))
        plane = rows[(abs(p[:,2])<.001)&(np.linalg.norm(p[:,:2],axis=1)>1)]
        before=plane.tobytes()
        frame=Footprint.make([0,0,0],rot.apply([0,0,1]),1.)
        candidate=repair_controlled(plane,frame,[(.11,-.06,.16)])
        self.assertEqual(plane.tobytes(),before)
        self.assertTrue(np.array_equal(xyz(plane),xyz(candidate[:len(plane)])))
        local = frame.project(xyz(candidate[len(plane):]))
        self.assertTrue((np.linalg.norm(local[:,:2]-[.11,-.06],axis=1)>=.16-1e-6).all())

    def test_solid_requires_review_and_preserves_other_instances(self):
        rows,members,guard,rot=slab()
        scene=Scene(rows,members|guard)
        with self.assertRaises(ValueError):
            propose(scene,members,solid=True)
        result=propose(scene,members,protected=guard,solid=True)
        self.assertTrue(result.info["solid"])
        self.assertFalse(guard[result.extra].any())
        self.assertFalse(guard[result.edited].any())
        # The protected center must not receive a new sample.
        protected_p = xyz(rows[guard])
        d=np.linalg.norm(xyz(result.patch)-protected_p,axis=1).min()
        self.assertGreater(d,1e-4)

    def test_island_cli_writes_new_masks_only(self):
        rows,members,_,rot=slab()
        other=rows.copy()
        for k,axis in enumerate("xyz"):
            other[axis]+=rot.apply([3,0,0])[k]
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            save(path/"model.ply",np.r_[rows,other])
            a=np.flatnonzero(members)
            np.save(path/"a.npy",a)
            np.save(path/"b.npy",a+len(members))
            output=path/"review"
            with patch("sys.argv",["review","--ply",str(path/"model.ply"),"--rows",
                                   str(path/"a.npy"),str(path/"b.npy"),"--out",str(output)]):
                with contextlib.redirect_stdout(StringIO()):
                    label_main()
            self.assertEqual(json.loads((output/"labels.json").read_text())["reassigned"],0)
            np.testing.assert_array_equal(np.load(output/"item_01.npy"),a)

    def test_contact_polish_does_not_change_geometry(self):
        rows,members,guard,_=slab()
        scene=Scene(rows,members|guard)
        a=propose(scene,members,guard,solid=True)
        b=propose(scene,members,guard,solid=True,polish=True)
        with self.assertRaises(ValueError):
            propose(scene,members,guard,polish=True)
        np.testing.assert_array_equal(a.extra,b.extra)
        np.testing.assert_array_equal(a.patch,b.patch)
        self.assertFalse(guard[b.edited].any())
        for key in BASE:
            if not key.startswith("f_dc"):
                np.testing.assert_array_equal(rows[key][b.edited],b.recolored[key])

    def test_optional_texture_has_same_positions(self):
        rows,_,_,rot=slab()
        p=rot.inv().apply(xyz(rows))
        plane = rows[(abs(p[:,2])<.001)&(np.linalg.norm(p[:,:2],axis=1)>1)]
        f=Footprint.make([0,0,0],rot.apply([0,0,1]),1.)
        old=repair_controlled(plane,f,method="baseline")
        candidate=repair_controlled(plane,f,method="texture")
        np.testing.assert_array_equal(xyz(old),xyz(candidate))
        np.testing.assert_array_equal(old["opacity"],candidate["opacity"])

    def test_repeated_points_do_not_bias_visible_material(self):
        from gs_background.round2 import _domain, _material
        rows,_,_,rot=slab()
        uv=rot.inv().apply(xyz(rows))[:,:2]
        ring=(np.linalg.norm(uv,axis=1)>1.2)&(np.linalg.norm(uv,axis=1)<1.65)
        floor=rows[ring]
        backing=np.repeat(floor,16)
        set_dc(backing,np.ones((len(backing),3)))
        dup=np.concatenate([floor,backing])
        uv=rot.inv().apply(xyz(dup))[:,:2]
        test=Scene(dup,np.zeros(len(dup),bool))
        height=np.r_[np.zeros(len(floor)),np.full(len(backing),-.07)]
        frame=Footprint.make([0,0,0],rot.apply([0,0,1]),1.)
        domain,_,lookup,_=_domain(uv[:len(floor)]/2,1/48.,4)
        _,_,center,_,_,_=_material(test,np.arange(len(dup)),uv,height,frame,
                                   domain,np.zeros_like(domain),lookup)
        np.testing.assert_allclose(center,[.34,.65,.27],atol=1e-4)


if __name__=="__main__":
    unittest.main()
