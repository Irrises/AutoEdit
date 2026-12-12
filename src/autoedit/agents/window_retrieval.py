"""Select and inspect candidate windows for each story beat."""

import json
from fractions import Fraction
from pathlib import Path

from pydantic import Field

from ..library.windows import contact_sheet
from ..media.selection import INSPECTION_EDGE, select_frames
from ..project import round_frames
from ..schemas import (
    Candidate,
    CandidatePackage,
    Contract,
)
from ..util import canonical, digest, write_json
from .memory import overview, source_order


class Choices(Contract):
    window_ids: list[str] = Field(max_length=3)


class InspectedWindow(Contract):
    window_id: str
    reason: str
    # Indices refer to frames on this window's sheet, numbered from zero.
    keep_frames: list[int] = Field(max_length=3)


class Inspections(Contract):
    accepted: list[InspectedWindow]


def retrieve(model, store, brief, story, library, assets, directory):
    memories = source_order(store.memories(library), assets)
    by_id = {m.memory_id: m for m in memories}
    summaries = {}
    for m in memories:
        a = assets[m.span.asset_id]
        summaries[m.memory_id] = [
            m.memory_id,
            a.asset_id,
            round(float((m.span.in_pts - a.start_pts) * a.time_base.value), 2),
            round(float((m.span.out_pts - m.span.in_pts) * a.time_base.value), 3),
            Path(a.path).name,
            m.observation.description[:650],
        ]
    packages = []
    # Keep shared fields first for successive beats. Each full beat appears once in story.
    shared = {"brief": brief.model_dump(), "story": story.model_dump()}
    # Windows previously considered are a hint only; the editor enforces true source overlap.
    recommended = []
    for beat in story.beats:
        folder = directory / ("beat_" + digest(beat.beat_id)[:10])
        top = [m.memory_id for m in store.search(library, beat.query)]
        # Search the entire bank, then fit the hits and a chronological overview in one prompt.
        other_ids = [mid for mid in by_id if mid not in top]
        visible = set(top + overview(other_ids, 24 - len(top)))
        query = (
            "Select 1–3 source windows to inspect for active_beat_id in story.beats. "
            "Adjacent windows may preserve an action. "
            "Choose enough usable, distinct coverage for the required shot duration. Return [] if absent. "
            "Include alternatives when uncertain. Each index row gives ID, asset, start, available seconds, filename and description. "
            "For beats longer than one window, select multiple usable windows to satisfy the beat minimum. FTS is only a hint. "
            "Avoid competing with other beats for the same footage when possible. "
            + json.dumps(
                dict(
                    **shared,
                    index=[row for mid, row in summaries.items() if mid in visible],
                    active_beat_id=beat.beat_id,
                    keyword_hits=top,
                    previously_recommended=recommended,
                ),
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )

        def valid_choices(answer):
            if not set(answer.window_ids) <= visible:
                raise ValueError(f"Use only supplied window IDs: {sorted(visible)}")
            if len(set(answer.window_ids)) != len(answer.window_ids):
                raise ValueError("Return distinct window IDs")

        choices = model.ask("retrieval", query, Choices, validate=valid_choices)
        ids = choices.window_ids
        store.consume(model.run_id, "tool", model.config.budgets)
        candidates = []
        if ids:
            observations = []
            evidence = {}
            for mid in ids:
                mem = by_id[mid]
                a = assets[mem.span.asset_id]
                frames = select_frames(
                    model.config,
                    a,
                    mem.span,
                    folder / "frames",
                    beat.query,
                    long_edge=INSPECTION_EDGE,
                )
                evidence[mid] = frames
                # Use the same sample numbers in both strips and in the editor.
                observations.append(contact_sheet([(mid + " A", a, frames[:4])], folder))
                if len(frames) > 4:
                    observations.append(
                        contact_sheet([(mid + " B", a, frames[4:])], folder, index_offset=4)
                    )

            def valid_frames(result):
                seen = set()
                for item in result.accepted:
                    mid = item.window_id
                    if mid not in evidence or mid in seen:
                        raise ValueError(
                            f"Choose each supplied window ID at most once: {list(evidence)}"
                        )
                    if (
                        not item.keep_frames
                        or len(set(item.keep_frames)) != len(item.keep_frames)
                        or any(not 0 <= index < len(evidence[mid]) for index in item.keep_frames)
                    ):
                        raise ValueError(
                            f"For {mid} choose 1–3 distinct frame indices between 0 and {len(evidence[mid]) - 1}"
                        )
                    seen.add(mid)

            result = model.ask(
                "retrieval_observe",
                "Inspect source images for the specified beat. Only return windows with useful visible evidence. "
                "For each, give a concise reason and 1–3 frame indices that must survive a trim of THAT window. "
                "Use the printed sample numbers directly (A: #0–3, B: #4–7). "
                "Use the minimum span needed to show the evidence. Do not choose a credit, black frame or unrelated "
                "reaction as an anchor. Name visible continuity issues and mention approximate good handles. "
                "Do not require every candidate to establish the entire beat on its own. "
                + canonical(dict(beat=beat.model_dump(), window_ids=ids)),
                Inspections,
                observations,
                capability="observe",
                validate=valid_frames,
            )
            for item in result.accepted:
                mid = item.window_id
                candidates.append(
                    Candidate(
                        memory_id=mid,
                        span=by_id[mid].span,
                        evidence=evidence[mid],
                        reason=item.reason,
                        uncertainties=[],
                        required_pts=sorted(
                            {evidence[mid][n].actual_pts for n in item.keep_frames}
                        ),
                    )
                )
        recommended.extend(c.memory_id for c in candidates)
        output = model.config.output
        fps = Fraction(output.fps_num, output.fps_den)
        frames = sum(
            round_frames(
                (c.span.out_pts - c.span.in_pts) * assets[c.span.asset_id].time_base.value * fps
            )
            for c in candidates
        )
        seconds = frames / fps
        enough = (
            bool(candidates)
            and frames + Fraction(1, 10**9) >= Fraction(str(beat.min_seconds)) * fps
        )
        gaps = (
            []
            if enough
            else [
                f"Verified candidates cover at most {float(seconds):.3f}s of the required {beat.min_seconds}s. Reallocate the beat or retrieve more distinct evidence."
            ]
        )
        pack = CandidatePackage(
            beat_id=beat.beat_id,
            status="complete" if enough else "insufficient",
            candidates=candidates,
            exclusions=[mid for mid in ids if mid not in {c.memory_id for c in candidates}],
            gaps=gaps,
            tool_calls=1,
        )
        write_json(folder / "package.json", pack)
        packages.append(pack)
    return packages
