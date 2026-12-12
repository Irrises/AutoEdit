import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from autoedit.agents import ordering
from autoedit.schemas import Asset, EditingBrief, Evidence, Rational, SourceSpan
from autoedit.util import file_hash


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Assemble every supplied numbered clip exactly once, in full, in narrative order.", True),
        ("Stitch all the clips together intact. Do not trim them.", True),
        ("将每段素材按叙事顺序完整拼接，每段只用一次。", True),
        ("Keep all the clips in full, but remove the opening title.", False),
        ("Do not use every clip in full. Assemble a shorter alternative.", False),
        ("Assemble three complete clips in slot order, each selected source in full.", False),
        ("Join scenes from every clip to tell a complete story.", False),
        ("所有素材完整拼接前先删除多余镜头。", False),
        ("不要把所有片段完整拼接，挑选其中几个。", False),
    ],
)
def test_order_intent_requires_all_assets_and_intact_content(text, expected):
    assert ordering.requires_whole_source_order(EditingBrief(theme=text)) is expected


def test_model_orders_full_spans_after_seeing_images_and_notes(tmp_path, monkeypatch):
    assets, spans, memories = [], [], []
    image = tmp_path / "frame.jpg"
    Image.new("RGB", (80, 44)).save(image)
    for i in range(12):
        aid = f"asset{i}"
        asset = Asset(
            asset_id=aid,
            sha256=aid,
            path=f"input{11 - i}.mov",
            fps=Rational(num=24, den=1),
            time_base=Rational(num=1, den=24000),
            start_pts=1290,
            end_pts=41290,
            frame_count=40,
            width=80,
            height=44,
            has_audio=False,
            cfr_verified=True,
            probe_path="",
        )
        span = SourceSpan(asset_id=aid, in_pts=asset.start_pts, out_pts=asset.end_pts)
        frame = Evidence(
            path=str(image), sha256=file_hash(image), requested_pts=1290, actual_pts=1290
        )
        # Source windows include a nonzero starting PTS and outnumber the 30-cut budget.
        for k in range(4):
            window = SourceSpan(asset_id=aid, in_pts=1290 + k * 10000, out_pts=11290 + k * 10000)
            memories.append(
                SimpleNamespace(
                    span=window,
                    observation=SimpleNamespace(description=f"action {aid} {k}"),
                    evidence=[frame.model_copy(update={"actual_pts": window.in_pts})],
                )
            )
        assets.append(asset)
        spans.append(span)

    def select(config, asset, span, directory, query, **kwargs):
        assert "full" in query and span.out_pts == asset.end_pts
        return [
            Evidence(path=str(image), sha256=asset.sha256, actual_pts=21290, requested_pts=21290)
        ]

    monkeypatch.setattr(ordering, "select_frames", select)
    permutation = list(range(12, 0, -1))

    def ask(role, prompt, schema, evidence, validate):
        assert role == "director" and "action asset11" in prompt
        assert 0 < len(evidence) <= 8
        assert all(Path(e.path).is_file() for e in evidence)
        for bad_order in ([1] * 12, [1, 2], list(range(12))):
            with pytest.raises(ValueError, match="exactly once"):
                validate(schema(order=bad_order, rationale="invalid"))
        response = schema(order=permutation, rationale="opening to closing image")
        validate(response)
        return response

    brief = EditingBrief(theme="Use every source in full in narrative order")
    proposal = ordering.order_sources(
        SimpleNamespace(config=None, ask=ask), brief, assets, spans, memories, tmp_path
    )
    assert [clip.span for clip in proposal.clips] == spans[::-1]
    assert len({clip.clip_id for clip in proposal.clips}) == len(assets)
    assert all(clip.edge_fade_ms == 0 for clip in proposal.clips)
    receipt = json.loads((tmp_path / "source_order.json").read_text())
    assert receipt["decision"]["order"] == permutation
    assert [row["span"] for row in receipt["sources"]] == [s.model_dump() for s in spans]

    with pytest.raises(ValueError, match="full registered"):
        ordering.order_sources(
            SimpleNamespace(),
            brief,
            assets[:1],
            [spans[0].model_copy(update={"out_pts": 11290})],
            memories,
            tmp_path,
        )
