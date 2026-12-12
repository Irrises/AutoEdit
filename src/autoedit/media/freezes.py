"""Measure frozen source ranges and propose their complement for explicit use."""

import re
from fractions import Fraction
from pathlib import Path
from statistics import median

from ..project import round_frames, validate_span
from ..schemas import Clip, EditProposal, SourceSpan
from ..util import command, write_json

# Select this operation only for an explicit request to remove a local hold.
# Code blocks describe output formats and must not be interpreted as edit instructions.
_HOLD = (
    r"\b(?:freezes?|frozen (?:frames?|sections?|stretches?|segments?|parts?)|"
    r"freeze[- ]frames?|(?:redundant|repeat(?:ed)?|duplicat(?:e|ed)) frames?)\b"
    r"|(?:卡住|卡顿|定格|冻结)(?:的)?(?:画面|部分|片段|区间|帧)?|重复帧"
)
_REMOVE = (
    r"\b(?:remove|delete|drop|cut(?: out)?|trim(?: out)?|excise|edit out|take out)\b"
    r"|去掉|去除|移除|删除|剔除|剪掉|剪除|切除"
)
_NEGATION = r"\b(?:do not|don't|never|avoid|without)\b|不要|不用|不许|禁止"
_ADDITIONAL_EDIT = (
    r"\b(?:reorder|resequence|narrate|color[- ]grade)\b|"
    r"\b(?:add|insert|create|make)\s+(?:an? |the )?"
    r"(?:highlight|montage|music|titles?|subtitles?|voiceover)|"
    r"重排|重新排序|蒙太奇|添加配乐|加字幕|添加字幕|生成旁白|制作集锦|调色"
)
_KEEP_HOLD = (
    r"\b(?:keep|preserve|retain|insert|create|add)\s+(?:the |some |any |an? )?"
    r"(?:intentional |deliberate )?(?:freez|froz|duplicat|repeated)|"
    r"(?:保留|添加|加入|制作)[^，。；,;]{0,8}(?:定格|重复帧|冻结|卡顿)"
)


def requires_freeze_removal(brief):
    """Recognize an explicit local repair, leaving composite edits to the general workflow."""
    text = "\n".join([brief.theme, *brief.required]).casefold().replace("’", "'")
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    forbidden = " ".join(brief.forbidden).casefold()
    if re.search(_HOLD, forbidden) and re.search(_REMOVE, forbidden):
        return False
    requested = False
    for clause in re.split(r"[.;!?,，。！？；、\n]+", text):
        if re.search(_KEEP_HOLD, clause):
            return False
        if re.search(_ADDITIONAL_EDIT, clause) and not re.search(_NEGATION, clause):
            return False
        hold = re.search(_HOLD, clause)
        action = re.search(_REMOVE, clause)
        if not (hold and action):
            continue
        if re.search(_NEGATION, clause[: action.start()]):
            return False
        if action.end() <= hold.start():
            between = clause[action.end() : hold.start()].strip()
            if action.group().isascii():
                modifiers = {
                    "the",
                    "all",
                    "any",
                    "every",
                    "each",
                    "both",
                    "of",
                    "these",
                    "those",
                    "accidental",
                    "unwanted",
                    "sustained",
                    "redundant",
                    "long",
                    "detected",
                }
                requested |= all(word in modifiers for word in between.split())
            else:
                requested |= len(between) <= 12 and not re.search(r"然后|接着|再把", between)
        elif hold.end() <= action.start():
            # e.g. “find the frozen segments and cut them out”, or “把冻结的帧剪掉”.
            requested |= not action.group().isascii() or bool(
                re.match(r"\s+(?:them|these|those|it)\b", clause[action.end() :])
            )
    return requested


def freeze_keep_clips(asset, span, directory):
    """Detect holds and build their chronological complement on the source frame grid."""
    validate_span(asset, span)
    directory = Path(directory)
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
                    edge_fade_ms=0,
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
    return clips


def detect_freezes(asset, span, directory):
    """Compatibility entry point for callers that expect a bounded editing proposal."""
    return EditProposal(
        rationale="Preserve source order and subtract sustained near-identical decoded frame runs.",
        clips=freeze_keep_clips(asset, span, directory),
    )


def executed_freeze_cuts(asset, span, clips):
    """Read source-frame gaps from the accepted single-source, chronological edit."""
    validate_span(asset, span)
    step = int(1 / asset.fps.value / asset.time_base.value)
    cursor = span.in_pts
    removed = []

    def add_gap(start, end):
        if start < end:
            removed.append(
                {
                    "type": "duplicated",
                    "start_frame": (start - asset.start_pts) // step,
                    "end_frame": (end - asset.start_pts) // step,
                }
            )

    if not clips:
        raise ValueError("Freeze repair has no retained source frames")
    for clip in clips:
        kept = clip.span
        validate_span(asset, kept)
        if not cursor <= kept.in_pts < kept.out_pts <= span.out_pts:
            raise ValueError(
                "Freeze repair requires ordered, nonoverlapping clips in the source span"
            )
        add_gap(cursor, kept.in_pts)
        cursor = kept.out_pts
    add_gap(cursor, span.out_pts)
    return {"glitches": removed}
