"""Order intact source clips using the same visual bank as a free edit."""

import re
from collections import defaultdict
from math import ceil
from pathlib import Path

from ..library.windows import BANK_EDGE, contact_sheet
from ..media.sampling import restore_frame, source_frames
from ..media.selection import select_frames
from ..project import validate_span
from ..schemas import Clip, Contract, EditProposal
from ..util import canonical, write_json
from .memory import overview


def requires_whole_source_order(brief):
    """Recognize an explicit all-source assembly request, leaving ambiguous briefs to free editing."""
    text = " ".join([brief.theme, *brief.required]).casefold().replace("’", "'")
    all_sources = re.search(
        r"\b(?:all|each|every|both) (?:of )?(?:(?:the|my|our|original|numbered|supplied|"
        r"provided|input|source|uploaded|whole|complete|these|those) ){0,5}"
        r"(?:clips?|sources?|videos?|files?|inputs?|footage)\b"
        r"|(?:所有|全部|每(?:个|一?段|份|条)|两个|两段)(?:的|原始|输入|提供的|上传的)*"
        r"(?:素材|源片|片段|原片|视频|文件)|(?:素材|片段|原片)全部",
        text,
    )
    keep_full = re.search(
        r"\b(?:in full|in (?:its|their) entirety|intact|untrimmed|full[- ]length|"
        r"without trimming|no trims?|(?:whole|entire|complete) (?:clips?|videos?|sources?|files?))\b"
        r"|完整|整段|原封不动|不(?:做)?裁剪|不裁切",
        text,
    )
    order_request = re.search(
        r"\b(?:order(?:ed|ing)?|reorder|rearrange|sequence|assemble|reassemble|concatenate|"
        r"join|stitch|append)\b|排序|顺序|拼接|串联|重排|组接",
        text,
    )
    if not (all_sources and keep_full and order_request):
        return False
    # A full-source request can also say “do not trim”; a positive trimming,
    # subset or repetition instruction requires the general editor.
    positive = re.sub(
        r"\b(?:do not|don't|never|without|no)\s+(?:trimm?\w*|delet\w*|remov\w*|"
        r"repeat\w*|cutting|cuts?)\b"
        r"|(?:不要|不能|不得|禁止|无需|不)(?:做)?(?:裁剪|裁切|删减|删除|剪短|重复)",
        "",
        text,
    )
    conflicts = (
        r"\b(?:subset|highlights?|excerpt\w*|trim(?:s|med|ming)?|delete|remove|omit|repeat|"
        r"cut out|(?:selected|chosen) (?:clips?|sources?))\b"
        r"|\b(?:choose|select|pick|use)\s+(?:only\s+)?(?:\d+|one|two|three|some|a few)\s+(?:of|from)\b"
        r"|\b(?:not all|not every|not each|not in full|except|excluding)\b"
        r"|\b(?:do not|don't|never)\s+(?:use|include|order|reorder|reassemble)\b"
        r"|挑选|选取部分|选用部分|裁剪|裁切|删减|删除|剪短|节选|摘取|重复播放|不必完整|不全部"
        r"|(?:不要|不能|不得|禁止|无需)(?:.{0,10})(?:排序|拼接|重排|保留全部)|不按.{0,8}排序"
    )
    if re.search(conflicts, positive):
        return False
    return not any(
        re.search(
            r"in full|intact|(?:whole|all) (?:clips|sources)|完整拼接|整段使用", rule.casefold()
        )
        for rule in brief.forbidden
    )


class SourceOrder(Contract):
    order: list[int]
    rationale: str


def storyboard_slots(brief):
    """Identify a request for one distinct intact clip per ordered storyboard entry."""
    if brief.storyboard and brief.operation in ("assemble_storyboard", "auto"):
        if any(not slot.strip() for slot in brief.storyboard):
            raise ValueError("Storyboard slots need nonempty descriptions")
        return brief.storyboard
    return _inline_slots(brief.theme, brief.operation == "assemble_storyboard")


_HEADING = re.compile(
    r"(?im)^[ \t]*(?:slot|shot|分镜|镜头)[ \t]*(\d+)(?!\d|\.\d)"
    r"(?:[ \t]*[:：.、-][ \t]*|[ \t]+|\r?\n)"
)


def _inline_slots(theme, explicit):
    sections = _HEADING.split(theme)
    if len(sections) < 3:
        return []
    instruction = sections[0].casefold()
    if not explicit and not (
        re.search(r"\bin full\b|\buntrimmed\b|\bintact\b|完整|整段", instruction)
        and re.search(r"\bdistinct\b|\bunique\b|without repetition|不重复|各不相同", instruction)
    ):
        return []
    numbers, slots = sections[1::2], [s.strip() for s in sections[2::2]]
    if not all(slots) or list(map(int, numbers)) != list(range(1, len(slots) + 1)):
        return []
    return slots


def slots_in_theme(brief, slots):
    """Only omit a second copy when the entire numbered list matches, including its tail."""
    return bool(slots) and _inline_slots(brief.theme, explicit=True) == list(slots)


def selection_query(brief, slots):
    """Keep the original text intact and mark the start of each storyboard entry."""
    query = brief.theme
    if slots_in_theme(brief, slots):
        return query, [m.start() for m in _HEADING.finditer(query) if m.start()]
    starts = []
    for slot in slots:
        starts.append(len(query) + 1)
        query += "\n" + slot
    return query, starts


def order_sources(
    model, brief, assets, spans, memories, directory, feedback="", *, slots=(), revision=None
):
    """Choose a permutation from source evidence. Source PTS are never model outputs."""
    directory = Path(directory)
    by_asset = defaultdict(list)
    for memory in memories:
        by_asset[memory.span.asset_id].append(memory)
    if len({asset.asset_id for asset in assets}) != len(assets) or not assets:
        raise ValueError("Whole-source ordering requires distinct input assets")

    query, starts = selection_query(brief, slots)
    inline = bool(slots) and query == brief.theme
    catalog, rows = [], []
    notes_per_asset = max(2, min(8, 36 // len(assets)))
    for label, (asset, span) in enumerate(zip(assets, spans, strict=True), 1):
        validate_span(asset, span)
        if (span.in_pts, span.out_pts) != (asset.start_pts, asset.end_pts):
            raise ValueError("Whole-source ordering requires the full registered source interval")
        notes = sorted(by_asset[asset.asset_id], key=lambda m: m.span.in_pts)
        if not notes:
            raise ValueError(f"No visual index entries for {asset.asset_id}")
        selected = select_frames(
            model.config,
            asset,
            span,
            directory / "frames",
            query,
            count=4,
            long_edge=BANK_EDGE,
            section_starts=starts,
        )
        anchors = notes[0].evidence[:1] + notes[-1].evidence[-1:]
        frames = {f.actual_pts: f for f in selected}
        cache = source_frames(model.config, directory / "frames")
        for anchor in anchors:
            if anchor.actual_pts not in frames:
                frames[anchor.actual_pts] = restore_frame(asset, anchor, cache, BANK_EDGE)
        rows.append((f"S{label}", asset, [frames[pts] for pts in sorted(frames)]))
        catalog.append(
            {
                "source": label,
                "filename": Path(asset.path).name,
                "observations": [
                    m.observation.description[:220] for m in overview(notes, notes_per_asset)
                ],
            }
        )

    # One labeled row per source, with both boundary evidence and query-conditioned frames.
    per_sheet = ceil(len(rows) / 8)
    sheets = [
        contact_sheet(rows[i : i + per_sheet], directory / "sheets", width=224)
        for i in range(0, len(rows), per_sheet)
    ]
    expected = list(range(1, len(assets) + 1))

    def permutation(answer):
        if slots:
            if (
                len(answer.order) != len(slots)
                or len(set(answer.order)) != len(slots)
                or not set(answer.order).issubset(expected)
            ):
                raise ValueError(
                    f"Choose {len(slots)} distinct source numbers from {expected} in slot order"
                )
            if revision:
                prior = revision["previous_order"]
                changed = {
                    i for i, (a, b) in enumerate(zip(prior, answer.order, strict=True), 1) if a != b
                }
                if not changed.intersection(revision["affected_slots"]):
                    raise ValueError("Revise at least one affected storyboard slot")
                if revision["swap_only"] and len(changed) != 2:
                    raise ValueError("Swap the affected slot with exactly one other slot")
                if not changed.issubset(revision["editable_slots"]):
                    raise ValueError(f"Keep unflagged slots unchanged: {revision}")
        elif sorted(answer.order) != expected:
            raise ValueError(f"Return every source number from {expected} exactly once")

    assignment = (
        "Choose one whole source for each storyboard slot, in the supplied slot order. "
        "Compare the described actions and camera work with the observed frames. "
        "Use distinct sources. A source can be left unused. Choose the best supported match "
        "for each slot and mention uncertainty in the rationale."
        + (
            f" Use the {len(slots)} numbered slots in Brief.theme."
            if inline
            else "\nSlots=" + canonical(slots)
        )
        if slots
        else "Arrange all intact source clips into the sequence requested by the user. "
        "Follow explicit ordering instructions. Otherwise infer narrative order from visual continuity."
    )
    answer = model.ask(
        "director",
        assignment + "\nEach numbered row S<n> shows one source in chronological order. "
        "Use its start and end, movement, action state, transitions, title cards and "
        "the provided observations to compare plausible neighbors. "
        "Return the integers from the source column (S<n> means n), never the numbers in filenames. "
        "Source numbers identify inputs and do not encode chronology. Return the ordered list "
        "of source numbers and a concise rationale naming visible cues.\nBrief="
        + canonical(brief.model_dump(exclude={"storyboard"} if slots else set()))
        + "\nSource catalog="
        + canonical(catalog)
        + (
            "\nChange only editable slots. If swap_only, swap the affected slot with one other. "
            + canonical(revision)
            if revision
            else ""
        )
        + "\nRevision feedback="
        + feedback,
        SourceOrder,
        sheets,
        validate=permutation,
    )
    clips = [
        Clip(
            clip_id=f"whole_{assets[i - 1].asset_id}",
            span=spans[i - 1],
            beat_id=f"slot_{position}" if slots else "",
            edge_fade_ms=0,
        )
        for position, i in enumerate(answer.order, 1)
    ]
    write_json(
        directory / "source_order.json",
        {
            "decision": answer.model_dump(),
            "revision": revision,
            "sources": [
                {"source": label, "filename": row["filename"], "span": span.model_dump()}
                for label, (row, span) in enumerate(zip(catalog, spans, strict=True), 1)
            ],
            "sheets": [sheet.model_dump() for sheet in sheets],
        },
    )
    return EditProposal(rationale=answer.rationale, clips=clips)
