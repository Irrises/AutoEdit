"""The optional CLIP/TSPO example must remain testable without installing PyTorch."""

import json
import runpy
from pathlib import Path

import pytest

from autoedit.agents.ordering import selection_query, storyboard_slots
from autoedit.media.selection import _query_coverage
from autoedit.schemas import EditingBrief

query_windows = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "examples" / "frame_selector_server.py")
)["query_windows"]


class ByteTokenizer:
    bos_token_id, eos_token_id = 256, 257

    def __call__(self, text, *, add_special_tokens, truncation, verbose):
        assert not truncation and not add_special_tokens
        return {"input_ids": list(text.encode())}


def verify(query, starts, limit=77):
    parts, coverage = query_windows(ByteTokenizer(), query, starts, limit)
    ids = list(query.encode())
    assert coverage["input_tokens"] == len(ids) + 2
    assert coverage["content_tokens"] == coverage["covered_tokens"] == len(ids)
    assert sum(coverage["windows_per_section"]) == len(parts)
    assert _query_coverage(query, coverage) == coverage
    for part, (start, end) in zip(parts, coverage["windows"], strict=True):
        assert 0 < end - start <= limit - 2
        assert part["input_ids"] == [256, *ids[start:end], 257]
    return parts, coverage


@pytest.mark.parametrize("size", [1, 8, 74, 75, 76, 142, 143, 671])
def test_token_windows_keep_exact_tail_and_special_tokens(size):
    query = "z" * (size - 1) + "!"
    parts, _ = verify(query, [])
    assert parts[-1]["input_ids"][-2] == ord("!")
    assert (len(parts) == 1) == (size <= 75)
    verify(query, [], limit=24)


def test_storyboard_sections_keep_heading_preamble_last_slot_and_unicode():
    text = "使用完整且不重复的素材\n镜头1：海边日落\n镜头2：" + "夜晚烟花" * 18 + "\n保留结尾"
    brief = EditingBrief(theme=text)
    query, starts = selection_query(brief, storyboard_slots(brief))
    assert query == text and starts == [text.index("镜头1"), text.index("镜头2")]
    _, report = verify(query, starts)
    assert report["windows_per_section"][:2] == [1, 1]
    assert report["windows_per_section"][2] > 1
    separate = EditingBrief(theme="Order", storyboard=["a", "b"])
    query, starts = selection_query(separate, separate.storyboard)
    assert (query, starts) == ("Order\na\nb", [6, 8])
    assert len(verify(query, starts)[0]) == 1


def test_changing_only_last_slot_changes_encoded_input():
    def split(last):
        slots = ["long context " * 20, last]
        query, starts = selection_query(EditingBrief(theme="Assemble"), slots)
        return verify(query, starts)[0]

    a, b = split("yellow taxi"), split("black truck")
    assert a[:-1] == b[:-1] and a[-1] != b[-1]


@pytest.mark.parametrize("starts", [[0], [100], [-1], [3, 2], [3, 3], [True], "bad"])
def test_reject_bad_offsets(starts):
    with pytest.raises(ValueError, match="offset"):
        query_windows(ByteTokenizer(), "a" * 100, starts, 77)


def test_incomplete_or_unverified_long_query_fails_closed():
    text = "test" * 30
    _, valid = verify(text, [])
    assert _query_coverage("short", None) is None
    for change in (
        None,
        {"covered_tokens": 75},
        {"input_tokens": 771},
        {"windows_per_section": [4]},
        {"windows": [[0, 75]]},
        {"windows": [[0, 75], [76, 120]]},
        {"windows": [[0, 120]]},
        {"windows": [[True, 75]]},
    ):
        with pytest.raises(ValueError):
            _query_coverage(text, None if change is None else {**valid, **change})
    assert json.loads(json.dumps(valid)) == valid


def test_oversized_query_is_rejected_without_partial_ranking():
    with pytest.raises(ValueError, match="exceeds 256"):
        query_windows(ByteTokenizer(), "q" * 20000, [], 77)


def test_noncomposable_tokenizer_keeps_exact_original_stream():
    class MergeTokenizer(ByteTokenizer):
        def __call__(self, text, **kwargs):
            return super().__call__(text.replace("ab", "#"), **kwargs)

    query = "x" * 60 + "ab" + "z" * 60
    windows, report = query_windows(MergeTokenizer(), query, [61], 77)
    assert report["windows_per_section"] == [2]
    assert report["content_tokens"] == 121
    assert any(ord("#") in window["input_ids"] for window in windows)
