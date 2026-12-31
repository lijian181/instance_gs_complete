import json
import io
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch as mock_patch

import numpy as np

from object_completion.appearance import main, refine, run_one
from object_completion.completion import Region, complete
from object_completion.__main__ import run
from object_completion.ply import DC, XYZ, ROT, SCALE, xyz, alpha, rgb, read, write
from object_completion.score_second import compare
from object_completion.__main__ import digest
from object_completion.evaluate import geometry
from object_completion.structure import _aligned, axial_colors, detect, continue_lines


def layers():
    fields = XYZ + DC + ROT + SCALE + ["opacity"] + [f"f_rest_{i}" for i in range(45)]
    rows = np.zeros(2*41*41, dtype=[(name, "<f4") for name in fields])
    x, y, z = np.indices((41,41,2)).reshape(3,-1)
    rows["x"], rows["y"], rows["z"] = x, y, z*10 - 5
    rows["opacity"], rows["rot_0"] = 2., 1.
    for key in SCALE:
        rows[key] = -.8
    rows["f_dc_1"] = np.where(z, .2, -.3)
    rows["f_rest_2"] = np.where(z, .13, -.4)
    return rows


class AppearanceTests(unittest.TestCase):
    def setUp(self):
        self.roi = Region("z+", 0., (12.,12.), (28.,28.))
        all_rows = layers()
        self.observed = all_rows[~self.roi.contains(xyz(all_rows))]

    def test_visible_only_and_in_bounds(self):
        observed = self.observed
        original = observed.tobytes()
        patch, stats = refine(observed,self.roi)
        self.assertEqual(original, observed.tobytes())
        self.assertEqual(stats["method"], "shell")
        self.assertGreater(len(patch), 32)
        self.assertTrue(self.roi.contains(xyz(patch)).all())
        self.assertTrue((alpha(patch) > 0).all())
        self.assertTrue(np.allclose(patch["z"],5.))
        self.assertTrue(np.allclose(patch["f_dc_1"],.2))
        self.assertTrue((patch["f_rest_2"]>0.).all())
        self.assertEqual(patch.tobytes(), refine(observed,self.roi)[0].tobytes())

    def test_harmonize_preserves_donor_geometry(self):
        base = complete(self.observed, self.roi)[1]
        out, info = refine(self.observed, self.roi, mode="harmonize")
        self.assertGreater(len(out),0)
        self.assertEqual(info["method"],"harmonized_donor")
        for k in XYZ + SCALE + ROT:
            np.testing.assert_array_equal(base[k], out[k])
        self.assertLessEqual(np.max(np.abs(rgb(out)-rgb(base))), 1.)
        self.assertTrue(np.all(alpha(out)<=alpha(base)+1e-6))

    def test_keep_regions_for_both_modes(self):
        keep = [[10., 10., 0., 30., 30., 10.]]
        for mode in ["harmonize","hybrid","balanced","directional","structured"]:
            p, _ = refine(self.observed,self.roi,protected=keep,mode=mode)
            self.assertEqual(len(p),0)
        with self.assertRaises(ValueError):
            refine(self.observed,self.roi,mode="undefined")

    def test_refuses_unsupported_extrapolation(self):
        p, stats = refine(self.observed,Region("z+",6.,(60.,60.),(72.,72.)))
        self.assertEqual(len(p),0)
        self.assertEqual(stats["method"],"abstain")

    def test_structured_mirror_keeps_matched_geometry(self):
        p, info = refine(self.observed,self.roi,mode="structured")
        base = complete(self.observed,self.roi)[1]
        self.assertEqual(info["method"],"structured_mirror")
        self.assertGreater(len(p),0)
        for key in XYZ+SCALE+ROT:
            np.testing.assert_array_equal(p[key],base[key])
        self.assertTrue(np.isfinite(p.view("<f4")).all())
        self.assertTrue(np.all(alpha(p)<=alpha(base)+1e-6))

    def test_direction_requires_visible_supported_edge_contrast(self):
        x = np.arange(96)
        left = np.ones((96,4))
        self.assertIsNone(_aligned(left,left))
        left[:,:3] = (.48 + .26*np.sin(x[:,None]/3)+.06*np.cos(x[:,None]/9))
        right = np.roll(left,4,axis=0)
        score, align = _aligned(left,right)
        self.assertGreater(score,.8)
        self.assertEqual(align,4)
        right[:,3] = .12
        self.assertIsNone(_aligned(left,right))

    def test_visible_stripes_cross_the_cut(self):
        obs = self.observed.copy()
        # Front side has a horizontal stripe; opposite surface is unchanged.
        for key in DC:
            obs[key] = np.where((obs["z"]>0)&(np.abs(obs["y"]-20.)<=2),-1.,1.)
        model = detect(obs,self.roi)
        self.assertIsNotNone(model)
        self.assertEqual(model[1],0)
        patch = obs[:3].copy()
        patch["x"] = 20.
        patch["y"] = [16.,20.,24.]
        patch["z"] = 5.
        stats = continue_lines(patch,self.roi,model)
        self.assertGreater(stats["transfer_fraction"],.5)
        lum = axial_colors(patch,self.roi).mean(1)
        self.assertLess(lum[1]+.15,min(lum[0],lum[2]))

    def test_balanced_reprojects_only_visible_donors(self):
        before = self.observed.tobytes()
        visible = self.observed.copy()
        keep = [[14,14,0,21,21,10]]
        p, stats = refine(visible, self.roi, protected=keep, mode="balanced")
        self.assertGreater(len(p),0)
        self.assertEqual(len(p),stats["shell_rows"] + stats["donor_rows"])
        self.assertTrue(self.roi.contains(xyz(p)).all())
        self.assertTrue(np.isfinite(p.view("<f4")).all())
        bounded = (xyz(p)>=keep[0][:3]) & (xyz(p)<=keep[0][3:])
        self.assertFalse(bounded.all(axis=1).any())
        self.assertEqual(before,visible.tobytes())

    def test_file_contract_does_not_use_target(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            src = root/"source"
            src.mkdir()
            write(src/"partial.ply",self.observed)
            run(self.observed,self.roi,src,[],.05)
            meta = run_one(src, root/"out", "hybrid")
            out = read(root/"out"/"completed.ply")
            self.assertEqual(out[:len(self.observed)].tobytes(), self.observed.tobytes())
            self.assertEqual(len(out),meta["added"]+len(self.observed))
            self.assertTrue(meta["preserved_rows_exact"])
            bad = json.loads((src/"candidate.json").read_text())
            bad["observed_hash"] = ""
            (src/"candidate.json").write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                run_one(src, root/"other", "hybrid")

    def test_single_partial_cli_accepts_standalone_roi_and_is_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root/"partial.ply",self.observed)
            bounds = {"side":"z+","gate":0.,"lo":[12.,12.],"hi":[28.,28.]}
            (root/"roi.json").write_text(json.dumps(bounds))
            flags = ["appearance","--input",str(root/"partial.ply"),"--mode","structured"]
            for dest, region in [
                ("from_json",["--region-json",str(root/"roi.json")]),
                ("from_flags",["--side","z+","--gate","0","--uv","12","12","28","28"]),
                ("replay",["--region-json",str(root/"from_json"/"candidate.json")]),
            ]:
                args = (flags[:-2] if dest == "from_flags" else flags) + region + ["--out",str(root/dest)]
                with mock_patch("sys.argv",args), redirect_stdout(io.StringIO()):
                    main()
                corrected = read(root/dest/"completed.ply")
                self.assertEqual(json.loads((root/dest/"candidate.json").read_text())["mode"], "structured")
                self.assertGreater(len(corrected),len(self.observed))
                self.assertEqual(corrected[:len(self.observed)].tobytes(),self.observed.tobytes())
                ref = read(root/"from_json"/"completed.ply")
                self.assertEqual(corrected.tobytes(),ref.tobytes())

    def test_single_partial_cli_rejects_changed_geometry_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root/"partial.ply",self.observed)
            region = {"region":{"side":"z+","gate":0.,"lo":[12.,12.],"hi":[28.,28.]},
                      "observed_hash":"different"}
            (root/"roi.json").write_text(json.dumps(region))
            flags = ["appearance","--input",str(root/"partial.ply"),"--mode","structured",
                     "--region-json",str(root/"roi.json"),"--out",str(root/"out")]
            with mock_patch("sys.argv",flags), self.assertRaisesRegex(ValueError,"different partial"):
                main()
            self.assertFalse((root/"out").exists())

    def test_scoring_excludes_bad_cuts_and_rejects_mismatched_inputs(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            src = root/"first"/"toy"/"z+"
            dest = root/"new"/"toy"/"z+"
            src.mkdir(parents=True)
            full = layers()
            held = self.roi.contains(xyz(full))
            write(root/"toy.ply",full)
            write(src/"partial.ply",self.observed)
            np.save(src/"retained_indices.npy", np.flatnonzero(~held))
            _, prior, initial = run(self.observed,self.roi,src,[],.05)
            updated = run_one(src,dest,"hybrid")
            old = {"side":"z+","status":"ok","geometry":{
                "selected":geometry(full[held],self.observed,prior,initial["spacing"])}}
            absent = dict(side="x-",status="insufficient_points")
            for folder, entry in [(src,old),(dest,dict(side="z+",**updated))]:
                (folder.parent/"summary.json").write_text(json.dumps({
                    "input_hash":digest(full), "cases":[entry, absent]}))
            result = compare(root/"first", root/"new", root)
            self.assertEqual(result["summary"]["eligible"],1)
            self.assertEqual(result["summary"]["insufficient"],1)
            full["f_dc_0"][held] = .3
            (root/"tampered").mkdir()
            write(root/"tampered"/"toy.ply",full)
            with self.assertRaisesRegex(ValueError, "hash"):
                compare(root/"first",root/"new",root/"tampered")


if __name__ == "__main__":
    unittest.main()
