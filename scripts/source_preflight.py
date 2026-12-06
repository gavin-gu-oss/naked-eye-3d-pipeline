#!/usr/bin/env python3
"""
OutFrame-GG source-clip preflight (v4.19.0).

Scores raw borderless clips (`3D-XX-初版成片*.mp4`) before any render, so a clip that cannot give a good break-out is
sent back for regeneration instead of costing a GPU run. Checks (pipeline/source_check.py, one per Block A rule in
SKILL.md): subject inside the window for the first 4 s, nothing between the subject and the lens, break-out time,
the frame still visible at the closest point, calm motion after the break-out, subject exposure.

Models: BiRefNet (subject mask, same pinned revision as the pipeline) and Depth Anything V2 Small (Apache-2.0) for
the occlusion check. Runs on CUDA, Apple MPS or CPU; at the default 4 samples/s a 10 s clip is 40 frames
(a few seconds on a GPU; on a small cloud CPU about an hour —
v4.26 `batch.py check-clips` runs it on a Modal T4). Network is needed once to download the two models.

  python3 scripts/source_preflight.py path/to/3D-25-初版成片.mp4 [more.mp4 | folder ...] [--tech F1] [--json out.json]

Exit code: 0 when every clip is PASS or WARN, 1 when any clip FAILs.
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from pipeline.config import load_model_lock  # noqa: E402
from pipeline.overlays import get_frame_border_mask, resolve_frame_layout  # noqa: E402
from pipeline.frame_check import detect_baked_border, finish_report  # noqa: E402
from pipeline.rules_3d import FIRST_FRAME_SSIM_WARN  # noqa: E402
from pipeline.source_check import (  # noqa: E402
    BREAK_WINDOW_SEC,
    clip_spec_checks,
    evaluate_source,
    first_frame_match,
)

CANVAS_W, CANVAS_H = 720, 1280
DEPTH_REPO = "depth-anything/Depth-Anything-V2-Small-hf"
DEPTH_REV = "5426e4f0f36572d16453bbda7a8389317b1bef99"


def cover_crop(img, w=CANVAS_W, h=CANVAS_H):
    ih, iw = img.shape[:2]
    s = max(w / iw, h / ih)
    nw, nh = int(round(iw * s)), int(round(ih * s))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    y0, x0 = (nh - h) // 2, (nw - w) // 2
    return img[y0:y0 + h, x0:x0 + w]


def sample_frames(path, fps_sample):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, int(round(fps / float(fps_sample))))
    out = []
    i = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i % step == 0:
            out.append((i / fps, cover_crop(fr)))
        i += 1
    cap.release()
    if not out:
        raise RuntimeError(f"cannot decode {path}")
    return out, fps, n, fps / step


class Models:
    def __init__(self, device=None, no_depth=False, biref_size=1024):
        import torch
        from torchvision import transforms
        from transformers import AutoModelForImageSegmentation

        if device is None:
            device = "cuda" if torch.cuda.is_available() else (
                "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
        self.torch, self.device = torch, device
        lock = load_model_lock()
        self.biref = AutoModelForImageSegmentation.from_pretrained(
            lock["birefnet"]["repository"], revision=lock["birefnet"]["revision"], trust_remote_code=True,
        ).to(device).eval()
        # the checkpoint ships fp16 weights: half on CUDA, float everywhere else (CPU / MPS conv needs matching dtypes)
        self.biref = self.biref.half() if device == "cuda" else self.biref.float()
        self.tf = transforms.Compose([
            transforms.ToPILImage(), transforms.Resize((biref_size, biref_size)), transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        self.depth = None
        if not no_depth:
            from transformers import pipeline as hf_pipeline
            self.depth = hf_pipeline("depth-estimation", model=DEPTH_REPO, revision=DEPTH_REV,
                                     device=0 if device == "cuda" else (device if device == "mps" else -1))

    def mask(self, bgr):
        t = self.tf(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(self.device)
        if self.device == "cuda":
            t = t.half()
        with self.torch.no_grad():
            p = self.biref(t)[-1].sigmoid().float()[0, 0].cpu().numpy()
        return cv2.resize(p, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR) > 0.5

    def depth_map(self, bgr):
        if self.depth is None:
            return None
        from PIL import Image
        d = self.depth(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))["predicted_depth"]
        d = d.squeeze().cpu().numpy().astype(np.float32)
        return cv2.resize(d, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR)


def check_clip(path, models, tech, fps_sample, break_window, dump=None, first_frame=None, progress=None):
    """`progress`: a label (e.g. the episode); prints frame count, elapsed time and time left about 8 times."""
    import time

    frames, fps, n, eff = sample_frames(path, fps_sample)
    cap = cv2.VideoCapture(path)
    vw, vh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    layout = resolve_frame_layout(tech)
    border = get_frame_border_mask(tech, size=(CANVAS_W, CANVAS_H), layout=layout)
    samples = []
    t0, every = time.time(), max(1, len(frames) // 8)
    for k, (t, bgr) in enumerate(frames, 1):
        samples.append({"t": t, "mask": models.mask(bgr), "depth": models.depth_map(bgr),
                        "luma": cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)})
        if progress and (k % every == 0 or k == len(frames)):
            el = time.time() - t0
            print(f"  {progress}: frame {k}/{len(frames)} on {models.device}, {el:.0f} s elapsed, "
                  f"about {el / k * (len(frames) - k):.0f} s left", flush=True)
    if dump:
        np.savez_compressed(dump, t=np.array([s["t"] for s in samples]),
                            masks=np.stack([s["mask"] for s in samples]),
                            depth=np.stack([s["depth"] for s in samples]) if samples[0]["depth"] is not None else 0,
                            border=border)
    rep = evaluate_source(samples, border, eff, break_window=break_window)
    # v4.20: container spec, baked-in borders and "does the clip start from the locked first frame"
    extra = clip_spec_checks(n / fps if fps else 0.0, fps, vw, vh)
    sides = sorted(set(detect_baked_border(cv2.cvtColor(frames[0][1], cv2.COLOR_BGR2GRAY)))
                   | set(detect_baked_border(cv2.cvtColor(frames[len(frames) // 2][1], cv2.COLOR_BGR2GRAY))))
    extra.append({"check": "baked_border", "level": "fail" if sides else "ok",
                  "detail": f"flat strip on {', '.join(sides)}" if sides else "none", "value": sides})
    if first_frame:
        still = cv2.imread(first_frame)
        if still is None:
            extra.append({"check": "first_frame_match", "level": "warn", "detail": f"cannot read {first_frame}",
                          "value": None})
        else:
            sim = first_frame_match(frames[0][1], cover_crop(still))
            ok = sim >= FIRST_FRAME_SSIM_WARN
            extra.append({"check": "first_frame_match", "level": "ok" if ok else "warn",
                          "detail": f"frame 0 vs locked first frame SSIM {sim:.2f}"
                          + ("" if ok else " (the clip may not start from the locked first frame)"),
                          "value": round(sim, 3)})
    merged = finish_report(rep["checks"] + extra)
    rep.update({"verdict": merged["verdict"], "score": merged["score"], "checks": merged["checks"],
                "clip": os.path.basename(path), "fps": round(fps, 3), "frames": n, "samples": len(samples),
                "size": [vw, vh], "tech": tech, "device": models.device})
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="clip files or folders (folders: *初版成片*.mp4)")
    ap.add_argument("--tech", default="F1", help="frame scheme the clip will be rendered with (default F1)")
    ap.add_argument("--fps-sample", type=float, default=4.0)
    ap.add_argument("--break-window", type=float, nargs=2, default=list(BREAK_WINDOW_SEC))
    ap.add_argument("--no-depth", action="store_true", help="skip the occlusion check (no depth model)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--json", default=None, help="write all reports to this file")
    ap.add_argument("--biref-size", type=int, default=1024,
                    help="BiRefNet input size; 512 is about 4x faster on CPU and enough for a first look")
    ap.add_argument("--dump-dir", default=None, help="save sampled masks and depth maps (.npz) for each clip here")
    a = ap.parse_args(argv)

    clips = []
    for p in a.inputs:
        if os.path.isdir(p):
            clips += sorted(glob.glob(os.path.join(p, "**", "*初版成片*.mp4"), recursive=True))
        else:
            clips.append(p)
    if not clips:
        print("no clips found", file=sys.stderr)
        return 2
    models = Models(device=a.device, no_depth=a.no_depth, biref_size=a.biref_size)
    if a.dump_dir:
        os.makedirs(a.dump_dir, exist_ok=True)
    reports, worst = [], 0
    for c in clips:
        dump = os.path.join(a.dump_dir, os.path.splitext(os.path.basename(c))[0] + ".npz") if a.dump_dir else None
        r = check_clip(c, models, a.tech, a.fps_sample, tuple(a.break_window), dump=dump)
        reports.append(r)
        worst = max(worst, {"PASS": 0, "WARN": 0, "FAIL": 1}[r["verdict"]])
        print(f"\n{r['clip']}: {r['verdict']} ({r['score']}/10)")
        for ck in r["checks"]:
            if ck["level"] != "ok":
                print(f"  [{ck['level'].upper()}] {ck['check']}: {ck['detail']}")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"schema": "outframe-source-preflight/1", "reports": reports}, f, ensure_ascii=False, indent=1)
    return worst


if __name__ == "__main__":
    sys.exit(main())
