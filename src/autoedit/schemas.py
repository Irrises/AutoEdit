"""Public contracts. Source intervals are absolute PTS, always half open."""

from fractions import Fraction
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class Rational(Contract):
    num: int = Field(gt=0)
    den: int = Field(gt=0)

    @property
    def value(self) -> Fraction:
        return Fraction(self.num, self.den)

    @classmethod
    def parse(cls, value: str):
        f = Fraction(value)
        return cls(num=f.numerator, den=f.denominator)


class OutputSpec(Contract):
    width: int = 1280
    height: int = 720
    canvas_policy: Literal["fixed", "match_selected_sources"] = "fixed"
    fps_num: int = 30
    fps_den: int = 1
    video_codec: Literal["libx264"] = "libx264"
    pixel_format: Literal["yuv420p"] = "yuv420p"
    audio_codec: Literal["aac"] = "aac"
    audio_sample_rate: Literal[48000] = 48000
    audio_channels: Literal[2] = 2
    missing_audio: Literal["silence", "mute"] = "silence"

    @model_validator(mode="after")
    def supported(self):
        if self.width <= 0 or self.height <= 0 or self.width % 2 or self.height % 2:
            raise ValueError("Output dimensions must be positive even integers")
        if self.fps_num <= 0 or self.fps_den <= 0:
            raise ValueError("Output frame rate must be positive")
        return self


class EditingBrief(Contract):
    operation: Literal[
        "auto", "free_edit", "order_sources", "assemble_storyboard", "remove_freezes"
    ] = "auto"
    theme: str = Field(min_length=1)
    target_seconds: float = Field(default=60, gt=0)
    min_seconds: float = Field(default=30, gt=0)
    max_seconds: float = Field(default=90, gt=0)
    required: list[str] = Field(default_factory=list)
    forbidden: list[str] = Field(default_factory=list)
    audio_policy: Literal["original", "mute"] = "original"
    speech_centric: bool = False
    storyboard: list[str] = Field(default_factory=list, max_length=20)

    @model_validator(mode="after")
    def duration_range(self):
        if not self.min_seconds <= self.target_seconds <= self.max_seconds:
            raise ValueError("Require min <= target <= max")
        return self


class Asset(Contract):
    asset_id: str
    sha256: str
    path: str
    time_base: Rational
    fps: Rational
    start_pts: int
    end_pts: int
    frame_count: int = Field(gt=0)
    width: int
    height: int
    has_audio: bool
    cfr_verified: bool
    probe_path: str

    @property
    def duration(self):
        return (self.end_pts - self.start_pts) * self.time_base.value


class SourceSpan(Contract):
    asset_id: str
    in_pts: int
    out_pts: int

    @model_validator(mode="after")
    def nonempty(self):
        if self.out_pts <= self.in_pts:
            raise ValueError("Source interval must have out_pts > in_pts")
        return self


class Evidence(Contract):
    path: str
    sha256: str
    requested_pts: int
    actual_pts: int


class Observation(Contract):
    description: str
    visible_events: list[str]
    uncertainties: list[str]


class ClipMemory(Contract):
    memory_id: str
    span: SourceSpan
    observation: Observation
    evidence: list[Evidence]
    model: str
    prompt_version: str
    transcript_refs: list[str] = Field(default_factory=list)


class StoryBeat(Contract):
    beat_id: str
    purpose: str
    query: str
    min_seconds: float = Field(gt=0)
    max_seconds: float = Field(gt=0)


class StoryPlan(Contract):
    rationale: str
    beats: list[StoryBeat] = Field(min_length=1, max_length=10)

    @model_validator(mode="after")
    def valid_beats(self):
        if len({b.beat_id for b in self.beats}) != len(self.beats):
            raise ValueError("Beat IDs must be unique")
        if any(b.min_seconds > b.max_seconds for b in self.beats):
            raise ValueError("Invalid beat duration range")
        return self


class RetrievalTask(Contract):
    beat: StoryBeat
    library_version: str
    timeline_version: int
    used_spans: list[SourceSpan] = Field(default_factory=list)
    locked_clip_ids: list[str] = Field(default_factory=list)
    max_tool_calls: int = Field(default=8, ge=1, le=8)


class Candidate(Contract):
    required_pts: list[int] = Field(default_factory=list)
    memory_id: str
    span: SourceSpan
    evidence: list[Evidence]
    reason: str
    uncertainties: list[str]


class CandidatePackage(Contract):
    beat_id: str
    status: Literal["complete", "partial", "insufficient", "budget_exhausted"]
    candidates: list[Candidate] = Field(max_length=3)
    exclusions: list[str]
    gaps: list[str]
    tool_calls: int


class Clip(Contract):
    clip_id: str
    span: SourceSpan
    beat_id: str = ""
    gain: float = Field(default=1, ge=0, le=2)
    edge_fade_ms: int = Field(default=15, ge=0, le=100)
    locked: bool = False


class Insert(Contract):
    kind: Literal["insert"]
    index: int = Field(ge=0)
    clip: Clip


class Remove(Contract):
    kind: Literal["remove"]
    clip_id: str


class Trim(Contract):
    kind: Literal["trim"]
    clip_id: str
    in_pts: int
    out_pts: int


class Replace(Contract):
    kind: Literal["replace"]
    clip_id: str
    span: SourceSpan


class Reorder(Contract):
    kind: Literal["reorder"]
    clip_ids: list[str]


class Lock(Contract):
    kind: Literal["lock"]
    clip_id: str
    locked: bool


Operation = Annotated[
    Insert | Remove | Trim | Replace | Reorder | Lock, Field(discriminator="kind")
]


class TimelinePatch(Contract):
    base_version: int = Field(ge=0)
    operation_id: str = Field(min_length=1)
    operations: list[Operation] = Field(min_length=1, max_length=100)


class PlacedClip(Clip):
    output_start_frame: int
    output_end_frame: int
    duration_frames: int
    quantization_error_seconds: float


class TimelineVersion(Contract):
    project_id: str
    version: int
    operation_id: str
    clips: list[PlacedClip]
    total_frames: int
    output: OutputSpec


class EditProposal(Contract):
    rationale: str
    clips: list[Clip] = Field(min_length=1, max_length=30)


class ReviewFinding(Contract):
    severity: Literal["info", "warning", "blocking"]
    category: Literal["content", "edit"]
    start_frame: int = Field(ge=0)
    end_frame: int = Field(gt=0)
    description: str
    suggested_action: str


class VisualReview(Contract):
    summary: str
    findings: list[ReviewFinding]


class ReviewIssue(ReviewFinding):
    timeline_version: int
    preview_sha256: str
    evidence: list[Evidence]


class AutoEditError(RuntimeError):
    pass


class BudgetExceeded(AutoEditError):
    pass
