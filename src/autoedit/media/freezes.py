"""Measure frozen source ranges and propose their complement for explicit use."""

import re
from fractions import Fraction
from statistics import median

from ..project import round_frames
from ..schemas import Clip, EditProposal, SourceSpan
from ..util import command, write_json


def detect_freezes(asset, span, directory):
    # Keep the first still frame. A freeze ending at EOF has no freeze_end in FFmpeg.
    log = command(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-v",
            "info",
            "-threads",
            "2",
            "-i",
            asset.path,
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            "setpts=PTS-STARTPTS,freezedetect=n=-52dB:d=0.5",
            "-f",
            "null",
            "-",
        ],
        log=directory / "freeze_detector.log",
    ).stderr
    step = int(1 / asset.fps.value / asset.time_base.value)
    start = None
    runs = []
    for kind, value in re.findall(r"lavfi\.freezedetect\.freeze_(start|end):\s*([\d.eE+-]+)", log):
        frame = round_frames(Fraction(value) * asset.fps.value)
        if kind == "start":
            start = frame + 1
        elif start is not None:
            runs.append((start, frame))
            start = None
    if start is not None:
        runs.append((start, asset.frame_count))
    first = (span.in_pts - asset.start_pts) // step
    last = (span.out_pts - asset.start_pts) // step
    # Absolute noise thresholds can include genuine low-motion frames at the
    # beginning of a hold. Compare with local motion before that boundary.
    import cv2

    capture = cv2.VideoCapture(asset.path)
    if not capture.isOpened():
        raise ValueError("Cannot inspect adjacent source frames for freeze boundaries")
    refined = []
    try:
        for s, e in runs:
            before = max(0, s - max(5, round(float(asset.fps.value) / 2)))
            stop = min(e, s + max(4, round(float(asset.fps.value) / 2)))
            capture.set(cv2.CAP_PROP_POS_FRAMES, before)
            changes = {}
            previous = None
            for i in range(before, stop):
                ok, image = capture.read()
                if not ok:
                    raise ValueError("Cannot decode source frame at freeze boundary")
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                if previous is not None:
                    changes[i] = cv2.mean(cv2.absdiff(gray, previous))[0]
                previous = gray
            baseline = [value for i, value in changes.items() if i < s]
            if baseline:
                limit = median(baseline) / 3
                for i in range(s, stop - 2):
                    if max(changes[j] for j in (i, i + 1, i + 2)) <= limit:
                        s = i
                        break
            refined.append((s, e))
    finally:
        capture.release()
    gaps = [(max(first, s), min(last, e)) for s, e in refined if max(first, s) < min(last, e)]
    cursor = first
    clips = []
    for left, right in [*gaps, (last, last)]:
        if cursor < left:
            clips.append(
                Clip(
                    clip_id=f"keep-{cursor}",
                    beat_id="preserve_source",
                    span=SourceSpan(
                        asset_id=asset.asset_id,
                        in_pts=asset.start_pts + cursor * step,
                        out_pts=asset.start_pts + left * step,
                    ),
                )
            )
        cursor = right
    if not clips:
        raise ValueError("No source frames remain after freeze detection")
    write_json(
        directory / "freeze_ranges.json",
        {
            "source": asset.asset_id,
            "fps": asset.fps.model_dump(),
            "unit": "half-open source frame indices",
            "coarse_runs": runs,
            "removed": gaps,
            "minimum_hold_seconds": 0.5,
            "noise_db": -52,
        },
    )
    return EditProposal(
        rationale="Preserve source order and subtract sustained near-identical decoded frame runs.",
        clips=clips,
    )
