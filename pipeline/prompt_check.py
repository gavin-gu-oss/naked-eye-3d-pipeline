"""
OutFrame-GG v4.20.0 — Block A prompt checks for the 3D series.

Plain text rules, no model: the same prompt always gets the same verdict. Each check mirrors a SKILL.md Step 2 rule
(v4.19 timecode standard); terms and thresholds live in pipeline/rules_3d.py. Banned words only count when no
negation ("NO", "zero", "without", ...) stands in the four words before them, so "STRICTLY NO black bars" passes.
"""
import re

from pipeline import rules_3d as R
from pipeline.frame_check import finish_report

_RANGE = re.compile(r"\[?\s*(\d+(?:\.\d+)?)\s*s?\s*[–\-—~]\s*(\d+(?:\.\d+)?)\s*s\b\]?")
_START_A = re.compile(r"(?im)^#+.*(?:block\s*a\b|a\s*块)")
_END_A = re.compile(r"(?im)^#+.*(?:block\s*b\b|b\s*块|小红书|发布)")
_WORD = re.compile(r"[A-Za-z0-9']+")
_NEG = re.compile(rf"^(?:{R.NEGATORS})$", re.I)
_EP_FRAME = re.compile(r"(3D-\d+)-首帧")
_CLAUSE = re.compile(r"[,;:]|\b(?:and|then|but|while|as)\b", re.I)


def extract_block_a(text):
    """The Block A section of a combined doc (up to Block B / 小红书 / 发布), or the whole text."""
    m = _START_A.search(text)
    if not m:
        return text
    rest = text[m.end():]
    e = _END_A.search(rest)
    return rest[:e.start()] if e else rest


def parse_timecodes(block):
    """[(start, end, text up to the next range)] for every `a–b s` range in the text."""
    ms = list(_RANGE.finditer(block))
    out = []
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(block)
        out.append((float(m.group(1)), float(m.group(2)), block[m.end():end]))
    return out


def _standard_segments(block):
    """{(a, b): text} for the standard segments, each running to the next standard segment (or `Audio:`)."""
    found = []
    for m in _RANGE.finditer(block):
        a, b = float(m.group(1)), float(m.group(2))
        for sa, sb in R.TIMECODES:
            if abs(a - sa) < 0.05 and abs(b - sb) < 0.05 and (sa, sb) not in [f[0] for f in found]:
                found.append(((sa, sb), m.start(), m.end()))
    found.sort(key=lambda f: f[1])
    out = {}
    for i, (key, _, end) in enumerate(found):
        stop = found[i + 1][1] if i + 1 < len(found) else len(block)
        seg = block[end:stop]
        au = re.search(r"(?im)^\s*audio\s*:", seg)
        out[key] = seg[:au.start()] if au else seg
    return out


_BOUND = re.compile(r"[.!?](?=\s)|\n|\]")


def _sentence_start(text, pos):
    starts = [m.end() for m in _BOUND.finditer(text, 0, pos)]
    return starts[-1] if starts else 0


def _sentence(text, pos):
    s = max(_sentence_start(text, pos), pos - 50)
    m = _BOUND.search(text, pos)
    return " ".join(text[s:m.start() if m else len(text)].split())[:120]


_AVOID_LINE = re.compile(r"^\s*(?:[-*]\s*)?\**\s*avoid\b", re.I)


def find_unnegated(pattern, text):
    """Sentences (<=120 chars) where `pattern` matches without a negation in the 4 words before it."""
    hits = []
    for m in re.finditer(pattern, text, re.I):
        line = text[text.rfind("\n", 0, m.start()) + 1:m.start()]
        if _AVOID_LINE.match(line):                      # V5.1 `Avoid: a, b, c` lists only what to leave out
            continue
        lead = text[_sentence_start(text, m.start()):m.start()]
        lead = _CLAUSE.split(lead)[-1]                   # a negation does not reach across ", ; and then but"
        before = _WORD.findall(lead)[-4:]
        if any(_NEG.match(w) for w in before):
            continue
        sent = _sentence(text, m.start())
        if sent not in hits:
            hits.append(sent)
    return hits


def _fmt(a, b):
    return f"{a:.1f}–{b:.1f}s"


def check_prompt(text, ep, frame_report=None):
    """Report {"verdict", "score", "checks"} for one episode's prompt text (a combined doc is cut to Block A)."""
    block = extract_block_a(text)
    segs = _standard_segments(block)
    checks = []

    def add(name, level, detail, value=None):
        checks.append({"check": name, "level": level, "detail": detail, "value": value})

    missing = [t for t in R.TIMECODES if t not in segs]
    add("timecodes", "fail" if missing else "pass",
        ("missing " + ", ".join(_fmt(*t) for t in missing) + " (v4.19 standard: "
         + " / ".join(_fmt(*t) for t in R.TIMECODES) + ")") if missing else "all four segments present",
        [list(t) for t in missing])

    approach = segs.get(R.TIMECODES[1])
    lo = f"{R.BREAK_WINDOW_SEC[0]:g}"
    if approach is None:
        add("break_out", "fail", f"no {_fmt(*R.TIMECODES[1])} segment to place the break-out in")
    elif lo in approach and re.search(r"\b(?:head|paws?|front)\b", approach, re.I):
        add("break_out", "pass", "break-out timed at 4.5–6.5 s and led by the head / front")
    else:
        add("break_out", "fail", "the approach segment must say the head or front paws break out at 4.5–6.5 s")

    refs = _EP_FRAME.findall(block)
    wrong = sorted({r for r in refs if r != ep})
    if not refs:
        add("first_frame_ref", "fail", f"no locked first frame named (expected {ep}-首帧.jpg)")
    elif wrong:
        add("first_frame_ref", "fail", f"refers to another episode's first frame: {', '.join(wrong)}", wrong)
    else:
        add("first_frame_ref", "pass", f"{ep}-首帧 referenced")

    ending = segs.get(R.TIMECODES[3])
    reasons = []
    if not re.search(R.CLOSEST_REQUIRED, block, re.I):
        reasons.append("no closest-distance limit (about one body length, in sharp focus)")
    before_ending = block.replace(ending, " ") if ending else block   # v4.27: the 吸猫 ending may fill the screen
    reasons += [f"too close before 7.6 s: \"{s}\"" for s in find_unnegated(R.CLOSEST_BANNED, before_ending)]
    add("closest", "warn" if reasons else "pass", "; ".join(reasons) or "ok")

    if ending is None:
        late = [t for a, _, t in parse_timecodes(block) if a >= R.TIMECODES[3][0] - 0.1]
        ending = " ".join(late)
    hits = [f"fast action after 7.6 s: \"{x}\"" for x in find_unnegated(R.ENDING_BANNED, ending)]
    hits += [f"touches the lens: \"{x}\"" for x in find_unnegated(R.ENDING_CONTACT, ending)]
    add("ending", "warn" if hits else "pass", "; ".join(hits) or "slow ending")
    audio_line = " ".join(m.group(0) for m in re.finditer(r"(?im)^\s*audio\s*:.*$", block)) or block
    purr = re.search(R.PURR_AUDIO, audio_line, re.I)
    add("purr_audio", "pass" if purr else "fail",
        "close breathing / purring asked for" if purr
        else "吸猫收尾: ask for close soft breathing and gentle purring in the Audio line")

    hits = find_unnegated(R.FRAME_BANNED, block)
    add("frame_terms", "fail" if hits else "pass",
        "; ".join(f"asks for something drawn into the picture: \"{s}\"" for s in hits) or "ok")

    hits = find_unnegated(R.CAMERA_BANNED, block)
    add("camera_terms", "fail" if hits else "pass",
        "; ".join(f"zoom / cut / hands: \"{s}\"" for s in hits) or "ok")

    add("audio", "pass" if re.search(r"no\s+background\s+music", block, re.I) else "fail",
        "NO background music present" if re.search(r"no\s+background\s+music", block, re.I)
        else "missing \"STRICTLY NO background music\"")

    hits = find_unnegated(R.LIGHT_RISK, block)
    dark = bool(frame_report and frame_report.get("subject_luma") is not None
                and frame_report["subject_luma"] < R.DARK_SUBJECT_LUMA)
    add("light", "warn" if (hits and dark) else "pass",
        ("; ".join(f"backlight / rim light on a dark subject: \"{s}\"" for s in hits) if (hits and dark)
         else ("noted (subject not dark): " + "; ".join(hits)) if hits else "ok"))

    hits = find_unnegated(R.FOREGROUND_RISK, block)
    add("foreground", "warn" if hits else "pass",
        "; ".join(f"shot through something in front: \"{s}\"" for s in hits) or "ok")

    return finish_report(checks)
