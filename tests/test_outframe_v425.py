"""v4.25 hook (Gavin Gu 2026-12-07, 方案③): 2 s from the break-out into the lean-in, cut to the front of the release cut."""
import json
import os
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.hook import HOOK_SEC, find_final, hook_window, make_release  # noqa: E402


def test_hook_window_starts_after_the_break_out_and_reaches_the_lean_in():
    assert hook_window(10.0, 5.5) == (6.8, 8.8)          # paws already out, arrival, lean-in and purr begin
    assert hook_window(10.0, 6.5) == (7.3, 9.3)          # a late pop moves the window with it
    assert hook_window(10.0, None) == (6.8, 8.8)         # no pop recorded: the standard timing
    assert hook_window(10.0, 8.5) == (8.0, 10.0)         # never past the end
    assert HOOK_SEC == 2.0


def _final(folder, ep, pop=5.5):
    os.makedirs(folder, exist_ok=True)
    silent = os.path.join(folder, "v.mp4")
    vw = cv2.VideoWriter(silent, cv2.VideoWriter_fourcc(*"mp4v"), 24, (108, 192))
    for i in range(240):
        vw.write(np.full((192, 108, 3), 10 + i, np.uint8))           # brightness = frame index: easy to locate
    vw.release()
    out = os.path.join(folder, f"{ep}-最终剪辑版-B块-Modal-L40S.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", silent, "-f", "lavfi", "-i",
                    "sine=frequency=440:sample_rate=48000:duration=10", "-c:v", "libx264", "-crf", "10",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", out], check=True)
    os.remove(silent)
    with open(os.path.join(folder, f"{ep}-render-manifest-Modal-L40S.json"), "w", encoding="utf-8") as f:
        json.dump({"pop": {"pop_start_sec": pop}}, f)
    return out


def _gray(path, idx):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, fr = cap.read()
    cap.release()
    return float(fr.mean())


def test_release_cut_puts_the_hook_first(tmp_path):
    folder = str(tmp_path / "3D-04-三花猫")
    _final(folder, "3D-04")
    assert find_final(folder, "3D-04")[0].endswith("-Modal-L40S.mp4")
    info = make_release(folder, "3D-04")
    out = info["path"]
    assert os.path.basename(out) == "3D-04-发布版.mp4" and info["window"] == [6.8, 8.8]
    cap = cv2.VideoCapture(out)
    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    assert abs(fps - 24) < 0.01 and abs(n - 288) <= 1                 # 2 s hook + 10 s film
    assert abs(_gray(out, 0) - (10 + int(6.8 * 24))) < 4               # opens on 6.8 s of the film
    assert abs(_gray(out, 48) - 10) < 4                                # then the film from 0.0 s
    a = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                                            "stream=duration,sample_rate", "-of", "json", out]))["streams"][0]
    assert abs(float(a["duration"]) - 12.0) < 0.08 and a["sample_rate"] == "48000"


def test_release_cut_is_not_mistaken_for_the_final(tmp_path):
    folder = str(tmp_path / "3D-05-黑白奶牛猫")
    _final(folder, "3D-05")
    make_release(folder, "3D-05")
    assert "发布版" not in find_final(folder, "3D-05")[0]
