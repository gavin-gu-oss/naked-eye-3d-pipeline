"""
v4.25 opening hook (Gavin Gu 2026-12-07 chose 方案③): the release cut opens with 2 s taken from the finished film — from just
after the break-out into the 吸猫 lean-in, so the paws over the frame and the start of the purring are both in it —
then hard-cuts to the film from 0.0 s. The QC'd film is not touched; the release cut is a new file, `<ep>-发布版.mp4`.
"""
import glob
import json
import os
import subprocess

HOOK_SEC = 2.0
HOOK_AFTER_POP = 0.8          # start this long after the detected break-out: the paws are already over the frame
HOOK_END_LEAD = 3.2           # ... but no earlier than 3.2 s before the end, so the window reaches the lean-in
AUDIO_EDGE_SEC = 0.03         # fade either side of the cut so it does not click
RELEASE_SUFFIX = "发布版"


def hook_window(dur_sec, pop_start_sec):
    """(start, end) of the hook in the film."""
    dur = float(dur_sec)
    t0 = dur - HOOK_END_LEAD
    if pop_start_sec is not None:
        t0 = max(t0, float(pop_start_sec) + HOOK_AFTER_POP)
    t0 = min(max(0.0, t0), dur - HOOK_SEC)
    return round(t0, 3), round(t0 + HOOK_SEC, 3)


def find_final(folder, ep):
    """(film, manifest or None): the delivered film of any channel, never a release cut."""
    films = sorted(p for p in glob.glob(os.path.join(folder, f"{ep}-最终剪辑版-B块*.mp4")) if RELEASE_SUFFIX not in p)
    if not films:
        return None, None
    film = films[-1]
    tag = os.path.basename(film)[len(f"{ep}-最终剪辑版-B块"):-len(".mp4")]
    for name in (f"{ep}-render-manifest{tag}.json", f"{ep}-render-manifest.json"):
        if os.path.isfile(os.path.join(folder, name)):
            return film, os.path.join(folder, name)
    return film, None


def _duration(path):
    out = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", path])
    return float(json.loads(out)["format"]["duration"])


def make_release(folder, ep):
    """Write `<ep>-发布版.mp4` (hook + film) next to the film; returns {path, window, film}."""
    film, manifest = find_final(folder, ep)
    if not film:
        raise FileNotFoundError(f"{ep}: no finished film (…-最终剪辑版-B块*.mp4) in {folder}")
    pop = None
    if manifest:
        with open(manifest, "r", encoding="utf-8") as f:
            pop = (json.load(f).get("pop") or {}).get("pop_start_sec")
    dur = _duration(film)
    t0, t1 = hook_window(dur, pop)
    e = AUDIO_EDGE_SEC
    flt = (f"[0:v]trim={t0}:{t1},setpts=PTS-STARTPTS[hv];"
           f"[0:a]atrim={t0}:{t1},asetpts=PTS-STARTPTS,afade=t=out:st={HOOK_SEC - e:.3f}:d={e}[ha];"
           f"[0:v]setpts=PTS-STARTPTS[mv];[0:a]asetpts=PTS-STARTPTS,afade=t=in:st=0:d={e}[ma];"
           f"[hv][ha][mv][ma]concat=n=2:v=1:a=1[v][a]")
    out = os.path.join(folder, f"{ep}-{RELEASE_SUFFIX}.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", film, "-filter_complex", flt, "-map", "[v]", "-map", "[a]",
                    "-r", "24", "-c:v", "libx264", "-crf", "16", "-preset", "medium", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", "-movflags", "+faststart", out],
                   check=True)
    return {"path": out, "window": [t0, t1], "film": film, "pop_start_sec": pop}
