"""Contracts for tasks whose valid edit space is narrower than a narrative recut."""

import re
from fractions import Fraction
from statistics import median
from typing import Literal

from .library.windows import contact_sheet
from .media import sample
from .project import round_frames
from .schemas import Clip, Contract, EditProposal, SourceSpan
from .util import canonical, command, write_json


class EditIntent(Contract):
    mode: Literal["narrative", "order_all", "match_slots", "remove_freezes"]
    slots: list[str]


class SourceOrder(Contract):
    order: list[int]
    rationale: str


def interpret(model, brief, source_count):
    def check(intent):
        if intent.mode == "match_slots" and not 1 <= len(intent.slots) <= source_count:
            raise ValueError("Whole-source slots require one distinct available source each.")
        if intent.mode == "remove_freezes" and source_count != 1:
            raise ValueError(
                "The frame-repair path accepts a single source. Use narrative for a multi-source recut."
            )

    return model.ask(
        "director",
        "Read the explicit delivery contract. Use order_all only when every supplied "
        "source must be used in full exactly once and you must determine playback order. Use match_slots "
        "when distinct entire source clips must match explicit storyboard slots. Copy the visual criteria "
        "for each slot, in order, including direction, composition, camera and action. Use remove_freezes "
        "only for a single source when asked to excise frozen stretches and preserve the rest. Otherwise use "
        "narrative. Return [] for slots except in match_slots. Source count="
        + str(source_count)
        + "\n"
        + canonical(brief),
        EditIntent,
        validate=check,
    )


def source_options(assets, spans, directory):
    rows = []
    for index, (asset, span) in enumerate(zip(assets, spans, strict=True), 1):
        frames = sample(asset, span, directory / "frames", count=4, long_edge=640)
        rows.append((f"S{index}", asset, frames))
    images = [
        contact_sheet(rows[start : start + 3], directory / "sheets", width=384)
        for start in range(0, len(rows), 3)
    ]
    return {
        "sources": [{"number": i, "span": span.model_dump()} for i, span in enumerate(spans, 1)],
        "sheets": [im.model_dump() for im in images],
    }


def select_whole(model, intent, brief, options, feedback, locked_slots=None):
    from .schemas import Evidence

    sources = {x["number"]: SourceSpan.model_validate(x["span"]) for x in options["sources"]}
    count = len(sources) if intent.mode == "order_all" else len(intent.slots)

    def check(result):
        if (
            len(result.order) != count
            or len(set(result.order)) != count
            or not set(result.order) <= sources.keys()
        ):
            raise ValueError(
                f"Return exactly {count} distinct valid source numbers from {list(sources)}"
            )
        for index, number in (locked_slots or {}).items():
            if result.order[index] != number:
                raise ValueError(f"Unflagged slot {index + 1} must keep source {number}")

    chosen = model.ask(
        "editor",
        "Compare the labeled source strips side by side. Each row is a different "
        "whole source and its frames run left to right. Match framing, camera motion and subject orientation. "
        "Use the visual progression to select the playback order. The numbering is an identifier only. "
        f"Return exactly {count} distinct numbers.\nTask="
        + canonical(brief)
        + "\nContract="
        + canonical(intent)
        + "\nFixed slot / source numbers (1-based): "
        + canonical({i + 1: n for i, n in (locked_slots or {}).items()})
        + "\nReview feedback="
        + feedback,
        SourceOrder,
        [Evidence.model_validate(x) for x in options["sheets"]],
        validate=check,
    )
    return EditProposal(
        rationale=chosen.rationale,
        clips=[
            Clip(clip_id=f"source-{n}", beat_id=f"slot-{i}", span=sources[n])
            for i, n in enumerate(chosen.order, 1)
        ],
    )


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
