"""
OutFrame-GG v4.20.0 — every rule value of the naked-eye 3D series, in one place.

The first-frame check (pipeline/frame_check.py), the prompt check (pipeline/prompt_check.py), the raw-clip check
(pipeline/source_check.py) and the batch tools read their thresholds from here, and nowhere else. Each value maps to a
rule in SKILL.md Step 1 / Step 2 (v4.19 timecode standard).
"""

REF_W = 1080

# ---- Timecode standard (SKILL.md v4.19) ------------------------------------------------------------------------
TIMECODES = ((0.0, 2.8), (2.8, 6.5), (6.5, 7.6), (7.6, 10.0))

# ---- Raw-clip checks (calibrated on the four golden sources, v4.19) ---------------------------------------------
OPENING_SEC = 4.0                 # the subject, tail and ears included, stays inside the window until here
OPENING_FAIL_SEC = 1.5            # over the frame before this: no build-up at all (FAIL); later but before 4 s: WARN
CONTACT_PX = 300                  # REF px over the frame that already counts as touching it (same as the pipeline)
BREAK_PX = 3000                   # REF px over the frame that counts as a real break-out
BREAK_WINDOW_SEC = (4.5, 6.5)     # planned break-out time
BREAK_TOO_EARLY_SEC = 2.0
OCCLUSION_WARN = 0.07             # share of the subject hidden by something nearer the lens
OCCLUSION_FAIL = 0.15
NEARER_MARGIN = 0.10              # relative inverse depth above the subject's median that counts as "in front"
SIZE_WARN_H = 0.60                # subject height / frame height above which occlusion is no longer checked
OUTLINE_RING_PX = 24              # canvas px just outside the window: the frame outline the viewer must still see
OUTLINE_FAIL_P10 = 0.45           # frame outline visible (10th percentile over the clip) below this: FAIL
OUTLINE_WARN_MIN = 0.55           # lowest outline visibility below this: WARN
ENDING_START_SEC = TIMECODES[3][0]  # v4.27: from here the 吸猫 ending may fill the whole screen (Gavin Gu 2026-12-07);
#                                    the frame outline is judged on the samples before it only
# Calibrated on the four golden sources (2 samples/s): outline visible p10 / min = G01 0.39 / 0.16 (the cat fills the
# screen, the frame is gone), S01 0.63 / 0.39, G02 0.72 / 0.71, G03 0.81 / 0.78. Subject height did not separate them:
# G02 reaches 88 % of the height and still reads well, because the frame stays visible above it.
MOTION_IOU_WARN = 0.55            # mask IoU between samples 1/8 s apart after the break-out
MIN_SUBJECT_FRAC = 0.01
LUMA_RANGE = (25.0, 235.0)

PENALTY = {"fail": 3.0, "warn": 1.0}

CLIP_DURATION = (9.8, 10.2)       # seconds
CLIP_FPS = 24.0
FIRST_FRAME_SSIM_WARN = 0.50      # frame 0 vs the locked first-frame still

# ---- First-frame checks (spec §4.3) -----------------------------------------------------------------------------
CENTRAL_ZONE = (0.20, 0.80, 0.30, 0.65)   # x0, x1, y0, y1 as fractions of the frame
OUTSIDE_FAIL = 0.15               # share of the subject outside the central zone
OUTSIDE_WARN = 0.10               # v4.20 calibration: a raised paw (3D-18, 7%) is not worth a warning
SUBJECT_H_FAIL = 0.50             # subject height / frame height
SUBJECT_H_WARN = (0.22, 0.40)
UI_TOP = 0.13                     # app UI bands (Xiaohongshu)
UI_BOTTOM = 0.17
WINDOW_BOTTOM_Y = 0.73            # lower edge of the default window
ASPECT = 9.0 / 16.0
ASPECT_TOL = 0.03                 # Flow clips are 672x1216, Gemini stills 768x1344 (~1.7% off 9:16)
MIN_SHORT_SIDE = 720
BAKED_BORDER_FRAC = 0.015         # strip width checked on each side
BAKED_BORDER_STD = 3.0
BAKED_BORDER_EDGE = 25.0          # luma step from the strip to the picture just inside it
PATH_NEAR_FRAC = 0.02             # share of the forward path nearer than its row (WARN only: ground geometry varies)
SUBJECT_LINK = 0.02               # parts within 2% of the width of the largest part belong to the subject
DARK_SUBJECT_LUMA = 90.0
BACKLIGHT_DELTA = 60.0
RIM_DELTA = 35.0
FLAT_DEPTH_SPAN = 0.15

# ---- Prompt checks (spec §4.4); regex fragments, matched case-insensitively ------------------------------------
CLOSEST_REQUIRED = r"one body length|body length from the lens|in sharp focus|whole subject in focus"
CLOSEST_BANNED = r"\bmacro\b|extreme close-up|\bfills? the (?:close-up )?frame"
ENDING_BANNED = r"\b(?:shake|shakes|shaking|whip|whips|pounce|pounces|swipe|swipes|jump|jumps|leap|leaps)\b"
ENDING_CONTACT = (r"\b(?:licks?|licking|touch(?:es|ing)?|press(?:es|ing)?|bumps?|boops?)\b[^.;\n]{0,30}"
                  r"\b(?:lens|camera)\b")                      # touching the lens smears focus over the frame
PURR_AUDIO = r"\b(?:purr|purrs|purring|breathing|breath|breaths)\b"   # v4.24 吸猫收尾: close breathing / purring
FRAME_BANNED = r"\b(?:black bars?|bezel|letterbox|picture frame|polaroid|text|logos?|watermarks?|subtitles?)\b"
CAMERA_BANNED = r"\b(?:zoom|zooms|zooming|cuts?|hands?)\b"
LIGHT_RISK = r"\b(?:backlit|backlight|rim light|rimming|golden hour|silhouette|sunset)\b"
FOREGROUND_RISK = (r"through the (?:leaves|grass|flowers|branches|bars)|behind the (?:leaves|grass|flowers|branches)"
                   r"|framed by")
NEGATORS = r"\b(?:no|not|without|zero|never)\b"
