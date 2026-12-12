from types import SimpleNamespace

import httpx
import pytest

from autoedit.media import selection
from autoedit.schemas import Evidence, SourceSpan


def test_explicit_uniform_preserves_existing_evidence(monkeypatch, tmp_path):
    frames = [Evidence(path="image.jpg", sha256="ab", actual_pts=3, requested_pts=3)]
    monkeypatch.setattr(selection, "sample", lambda *args, **kwargs: frames)
    span = SourceSpan(asset_id="source", in_pts=0, out_pts=4)
    for settings in ({}, {"frame_selection": {"strategy": "uniform"}}):
        cfg = SimpleNamespace(data={"retrieval": settings})
        assert selection.select_frames(cfg, None, span, tmp_path, "a beat", long_edge=512) == frames
    assert len(list(tmp_path.glob("selection_*.json"))) == 1


@pytest.mark.parametrize("indices", [[0, 1], [1, 1], [1, 0], [-1, 1], [True, 1], [0]])
def test_ranker_indices_must_match_evidence(monkeypatch, tmp_path, indices):
    path = tmp_path / "frame.jpg"
    path.write_bytes(b"test fixture")
    frames = [
        Evidence(path=str(path), sha256="ab", actual_pts=i, requested_pts=i) for i in range(4)
    ]
    monkeypatch.setattr(selection, "sample_midpoints", lambda *args: frames)
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json={"indices": indices}))
    client = httpx.Client(transport=transport)
    monkeypatch.setattr(selection.httpx, "Client", lambda **kwargs: client)
    cfg = SimpleNamespace(
        data={
            "retrieval": {"frame_selection": {"strategy": "tspo", "endpoint": "http://localhost"}}
        }
    )
    span = SourceSpan(asset_id="source", in_pts=0, out_pts=4)
    if indices == [0, 1] and type(indices[0]) is int:
        out = selection.select_frames(cfg, None, span, tmp_path, "a beat", long_edge=512, count=2)
        assert [f.actual_pts for f in out] == indices
    else:
        with pytest.raises(ValueError):
            selection.select_frames(cfg, None, span, tmp_path, "a beat", long_edge=512, count=2)
