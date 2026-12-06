"""v4.24 吸猫收尾 (Gavin Gu 2026-12-07, 方案①): the kitten leans in at the end, breathing and purring stay audible."""
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.delivery import BGM_ENDING_DUCK_DB, bgm_duck_window, build_audio_args  # noqa: E402
from pipeline.prompt_check import check_prompt  # noqa: E402


def _rms_db(wav, t0, t1, sr=48000):
    x = np.frombuffer(wav, dtype=np.int16).astype(np.float32).reshape(-1, 2)[:, 0] / 32768.0
    seg = x[int(t0 * sr):int(t1 * sr)]
    return 20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9)


def test_bgm_is_ducked_in_the_ending(tmp_path):
    bgm = str(tmp_path / "bgm.wav")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "aevalsrc=0.5*sin(2*PI*440*t):s=48000:d=12",
                    bgm], check=True)
    ins, flt, mp = build_audio_args("unused.mp4", False, bgm, 10.0, loudnorm=False)
    out = str(tmp_path / "o.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=gray:s=64x112:r=24:d=10"]
                   + ins + flt + mp + ["-c:v", "libx264", "-preset", "ultrafast", "-c:a", "pcm_s16le", "-ar", "48000",
                                       "-ac", "2", str(tmp_path / "o.mov")], check=True)
    wav = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(tmp_path / "o.mov"), "-f", "s16le", "-ac", "2",
                                   "-ar", "48000", "-"])
    t0, t1 = bgm_duck_window(10.0)
    assert (t0, t1) == (7.4, 7.8)
    before, after = _rms_db(wav, 5.0, 7.0), _rms_db(wav, 8.0, 9.2)
    assert abs((after - before) - BGM_ENDING_DUCK_DB) < 1.0          # about 10 dB quieter in the ending


def test_duck_window_follows_the_clip_end():
    assert bgm_duck_window(20.0) == (17.4, 17.8)


BASE = """Single unbroken 10-second live-action shot, vertical 9:16 full-bleed edge-to-edge image, static locked-off tripod at the kitten's eye level, no camera movement, no zoom. Start directly from the locked first frame 3D-04-首帧.jpg.
[0.0–2.8s] The kitten sniffs a leaf.
[2.8–6.5s] The kitten walks straight toward the lens, speeding up; between 4.5 and 6.5 seconds its head and front paws cross the lower window edge first.
[6.5–7.6s] The kitten stops about one body length from the lens, in sharp focus, the whole kitten in focus.
[7.6–10.0s] {ending}
Audio: {audio}, no background music, no vocals.
Avoid: text, watermark, human hands, collar, clothes, extra limbs"""


def _check(ending, audio):
    r = check_prompt(BASE.format(ending=ending, audio=audio), "3D-04")
    return {c["check"]: c["level"] for c in r["checks"]}


def test_lean_in_ending_with_purring_passes():
    lv = _check("The kitten slowly leans in toward the lens and sniffs it; its face grows to about half the image "
                "width, eyes in sharp focus.", "close soft breathing, then gentle purring close to the mic")
    assert lv["ending"] == "pass" and lv["purr_audio"] == "pass"


def test_touching_the_lens_is_a_warning():
    lv = _check("The kitten licks the lens.", "gentle purring")
    assert lv["ending"] == "warn"


def test_missing_purr_fails():
    """Gavin Gu 01:58: the sound has to be written into the prompt — breathing / purring is required, not optional."""
    assert _check("The kitten slowly blinks.", "soft footsteps")["purr_audio"] == "fail"
