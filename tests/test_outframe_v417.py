"""
v4.17.0: golden-sample regression bench. Manifest rules, file verification, render plan with channel policy,
acceptance + baseline comparison on synthetic render outputs, and the Modal `source_folder` resolver.
"""
import copy
import json
import os
import sys
import tempfile
import unittest

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO_ROOT, os.path.join(_REPO_ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import golden_bench as gb  # noqa: E402
from pipeline.config import channel_output_filename  # noqa: E402
from pipeline.modal_app import resolve_modal_source_dir  # noqa: E402


def _write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)


def _fake_render(root, sample, gpu="L40S", avg=9.2, pop_avg=9.1, suspects=2, pop_start=6.4, transitions=1,
                 ghost_before=4, ghost_after=0, elapsed=900.0, sha=None, frames=240, dims=None):
    ep = sample["episode"]
    folder = os.path.join(root, sample["drive_folder"])
    _write(os.path.join(folder, channel_output_filename(ep, "modal", gpu, "manifest")), {
        "pop": {"pop_mode": "approach", "pop_start_sec": pop_start, "pop_transitions": transitions,
                "contact_guard": {"ghost_frames_before": ghost_before, "ghost_frames_after": ghost_after}},
        "outputs": {"output_sha256": "f" * 64},
    })
    _write(os.path.join(folder, f"{ep}-quality-summary.json"), {
        "pipeline_version": "4.17.0", "pipeline_git_sha": "abc",
        "source_sha256": sha or sample["files"]["source"]["sha256"], "total_frames": frames,
        "final_score": {"overall_grade": "A", "avg_score_12d": avg, "min_score_12d": 8.0},
        "quality_gate": {"status": "PASS", "metrics": {"active_pop_avg_score_12d": pop_avg}},
        "dimension_averages": dims or {k: 9.0 for k in gb.DIMENSIONS},
        "initial_suspect_frames": suspects + 3, "remaining_suspect_frames": suspects, "elapsed_sec": elapsed,
    })


class TestV417GoldenManifest(unittest.TestCase):
    def setUp(self):
        self.m = gb.load_manifest()

    def test_set_is_three_core_plus_one_stress(self):
        tiers = [s["tier"] for s in self.m["samples"]]
        self.assertEqual(tiers.count("core"), 3)
        self.assertEqual(tiers.count("stress"), 1)
        self.assertEqual([s["episode"] for s in gb.select_samples(self.m, "core")], ["3D-25", "3D-16", "3D-20"])

    def test_every_sample_maps_to_a_known_preset_and_raw_clip_rule(self):
        from pipeline.config import KNOWN_PRESETS
        for s in self.m["samples"]:
            self.assertIn(s["episode"], KNOWN_PRESETS)
            self.assertTrue(s["drive_folder"].startswith(s["episode"] + "-"))
            self.assertEqual(s["files"]["source"]["name"], f"{s['episode']}-初版成片.mp4")

    def test_validator_rejects_folder_of_other_episode(self):
        bad = copy.deepcopy(self.m)
        bad["samples"][0]["drive_folder"] = "3D-16-wrong"
        with self.assertRaises(ValueError):
            gb.validate_manifest(bad)

    def test_validator_rejects_duplicate_ids(self):
        bad = copy.deepcopy(self.m)
        bad["samples"][1]["id"] = bad["samples"][0]["id"]
        with self.assertRaises(ValueError):
            gb.validate_manifest(bad)


class TestV417GoldenFiles(unittest.TestCase):
    def test_verify_and_stage_detect_tampering(self):
        m = copy.deepcopy(gb.load_manifest())
        s = m["samples"][0]
        with tempfile.TemporaryDirectory() as src, tempfile.TemporaryDirectory() as out:
            for kind, payload in (("source", b"clip-bytes"), ("first_frame", b"jpg-bytes")):
                p = os.path.join(src, s["files"][kind]["name"])
                with open(p, "wb") as f:
                    f.write(payload)
                s["files"][kind]["sha256"] = gb.sha256_file(p)
                s["files"][kind]["bytes"] = len(payload)
            rows = gb.verify_files(m, src, [s])
            self.assertTrue(all(r["status"] == "ok" for r in rows))
            staged = gb.stage_files(m, src, out, [s])
            self.assertTrue(all(os.path.dirname(p).endswith(s["drive_folder"]) for p in staged))
            with open(os.path.join(src, s["files"]["source"]["name"]), "wb") as f:
                f.write(b"clip-bytez")                                   # same size, different content
            self.assertEqual(gb.verify_files(m, src, [s])[0]["status"], "sha_mismatch")
            with self.assertRaises(RuntimeError):
                gb.stage_files(m, src, out, [s])

    def test_missing_file_reported(self):
        m = gb.load_manifest()
        with tempfile.TemporaryDirectory() as src:
            self.assertTrue(all(r["status"] == "missing" for r in gb.verify_files(m, src)))


class TestV417GoldenPlan(unittest.TestCase):
    def test_modal_plan_pins_the_golden_folder(self):
        m = gb.load_manifest()
        cmds = gb.build_plan(gb.select_samples(m, "core"))
        self.assertEqual(len(cmds), 3)
        for c, s in zip(cmds, gb.select_samples(m, "core")):
            self.assertIn("modal run pipeline/modal_app.py", c)
            self.assertIn(f"--source-folder '_golden/{s['drive_folder']}'", c)
            self.assertIn("--force", c)

    def test_kaggle_t4_needs_approval(self):
        m = gb.load_manifest()
        with self.assertRaises(PermissionError):
            gb.build_plan(gb.select_samples(m, "core"), channel="kaggle")
        self.assertEqual(len(gb.build_plan(gb.select_samples(m, "core"), channel="kaggle", approve_kaggle_t4=True)), 3)


class TestV417GoldenCheck(unittest.TestCase):
    def setUp(self):
        self.m = gb.load_manifest()
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def _all(self, **over):
        for s in self.m["samples"]:
            _fake_render(self.root, s, **over.get(s["id"], {}))

    def test_clean_run_passes(self):
        self._all()
        res = gb.run_check(self.m, self.root)
        self.assertEqual(res["overall"], "pass")
        self.assertEqual(res["samples"]["S01"]["verdict"], "report")
        self.assertIn("PASS", gb.render_markdown(res))

    def test_ghost_paw_fails_core_sample(self):
        self._all(G01={"ghost_after": 3})
        res = gb.run_check(self.m, self.root)
        self.assertEqual(res["overall"], "fail")
        self.assertIn("ghost_frames_after:3", res["samples"]["G01"]["failures"])

    def test_pop_outside_window_and_wrong_source_fail(self):
        self._all(G02={"pop_start": 9.6}, G03={"sha": "0" * 64})
        res = gb.run_check(self.m, self.root)
        self.assertTrue(any(f.startswith("pop_start_sec") for f in res["samples"]["G02"]["failures"]))
        self.assertIn("source_sha256_mismatch", res["samples"]["G03"]["failures"])

    def test_stress_sample_never_blocks(self):
        self._all(S01={"avg": 6.0, "ghost_after": 9})
        res = gb.run_check(self.m, self.root)
        self.assertEqual(res["overall"], "pass")
        self.assertEqual(res["samples"]["S01"]["verdict"], "report")
        self.assertTrue(res["samples"]["S01"]["failures"])

    def test_missing_outputs_and_hard_qc_abort(self):
        self._all()
        g02 = self.m["samples"][1]
        folder = os.path.join(self.root, g02["drive_folder"])
        os.remove(os.path.join(folder, f"{g02['episode']}-quality-summary.json"))
        _write(os.path.join(folder, f"{g02['episode']}-render-manifest-FAILED.json"), {})
        res = gb.run_check(self.m, self.root)
        self.assertEqual(res["samples"]["G02"]["failures"], ["status:hard_qc_failed"])

    def test_baseline_regression_and_freeze(self):
        self._all()
        base = gb.freeze_baseline(gb.run_check(self.m, self.root))
        self.assertEqual(set(base["samples"]), {"G01", "G02", "G03", "S01"})
        dims = {k: 9.0 for k in gb.DIMENSIONS}
        dims["edge_precision"] = 8.2
        with tempfile.TemporaryDirectory() as root2:
            for s in self.m["samples"]:
                over = {"avg": 8.8, "suspects": 7, "pop_start": 7.2, "elapsed": 1400.0, "dims": dims} if s["id"] == "G02" else {}
                _fake_render(root2, s, **over)
            res = gb.run_check(self.m, root2, baseline=base)
            g = res["samples"]["G02"]
            self.assertEqual(g["verdict"], "fail")
            self.assertTrue(any(f.startswith("regress:avg_score_12d") for f in g["failures"]))
            self.assertTrue(any(f.startswith("regress:remaining_suspects") for f in g["failures"]))
            self.assertTrue(any(w.startswith("regress:edge_precision") for w in g["warnings"]))
            self.assertTrue(any(w.startswith("pop_start_shift") for w in g["warnings"]))
            self.assertTrue(any(w.startswith("slower") for w in g["warnings"]))
            with self.assertRaises(ValueError):
                gb.freeze_baseline(res)

    def test_cli_check_exit_codes(self):
        self._all()
        out = os.path.join(self.root, "r.json")
        rep = os.path.join(self.root, "r.md")
        self.assertEqual(gb.main(["check", "--outputs", self.root, "--no-baseline", "--save-results", out,
                                  "--report", rep]), 0)
        _fake_render(self.root, self.m["samples"][0], ghost_after=2)
        self.assertEqual(gb.main(["check", "--outputs", self.root, "--no-baseline", "--save-results", out,
                                  "--report", rep]), 1)


class TestV417ModalSourceFolder(unittest.TestCase):
    def test_golden_subdir_is_invisible_to_production_and_pinned_for_golden(self):
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, "3D-25-英短金渐层"))
            os.makedirs(os.path.join(root, "3D-250-other"))
            os.makedirs(os.path.join(root, "_golden", "3D-25-G01-短毛浅色-触框爪"))
            self.assertTrue(resolve_modal_source_dir(root, "3D-25").endswith("3D-25-英短金渐层"))         # production
            g = resolve_modal_source_dir(root, "3D-25", "_golden/3D-25-G01-短毛浅色-触框爪")
            self.assertTrue(g.endswith(os.path.join("_golden", "3D-25-G01-短毛浅色-触框爪")))
            with self.assertRaises(ValueError):
                resolve_modal_source_dir(root, "3D-25", "3D-250-other")
            with self.assertRaises(ValueError):
                resolve_modal_source_dir(root, "3D-25", "_golden/../3D-25-英短金渐层")
            with self.assertRaises(FileNotFoundError):
                resolve_modal_source_dir(root, "3D-25", "_golden/3D-25-missing")
            with self.assertRaises(FileNotFoundError):
                resolve_modal_source_dir(root, "3D-99")


if __name__ == "__main__":
    unittest.main()
