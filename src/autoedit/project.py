"""The only timeline writer. Optimistic versions + idempotent transactions."""

from fractions import Fraction
from math import ceil

from .schemas import (
    Clip,
    EditingBrief,
    OutputSpec,
    PlacedClip,
    SourceSpan,
    TimelinePatch,
    TimelineVersion,
)
from .util import canonical, digest


def round_frames(value: Fraction):
    return (2 * value.numerator + value.denominator) // (2 * value.denominator)


def validate_span(asset, span):
    if (
        span.asset_id != asset.asset_id
        or not asset.start_pts <= span.in_pts < span.out_pts <= asset.end_pts
    ):
        raise ValueError("Source interval is outside the registered asset")
    if not asset.cfr_verified:
        raise ValueError("Frame-accurate path requires verified CFR")
    step = 1 / asset.fps.value / asset.time_base.value
    if any(((p - asset.start_pts) / step).denominator != 1 for p in (span.in_pts, span.out_pts)):
        raise ValueError("Source interval must align with source frame PTS")


def span_seconds(asset, start, end):
    step = 1 / asset.fps.value / asset.time_base.value

    def pts(sec):
        return asset.start_pts + int(round_frames(Fraction(str(sec)) * asset.fps.value) * step)

    span = SourceSpan(asset_id=asset.asset_id, in_pts=pts(start), out_pts=pts(end))
    validate_span(asset, span)
    return span


class ProjectService:
    def __init__(self, store):
        self.store = store

    def create(self, project_id, brief: EditingBrief, output: OutputSpec, *, assets=()):
        with self.store.transaction():
            row = self.store.db.execute(
                "SELECT brief,output FROM projects WHERE id=?", (project_id,)
            ).fetchone()
            if row and (
                EditingBrief.model_validate_json(row[0]) != brief
                or OutputSpec.model_validate_json(row[1]) != output
            ):
                raise ValueError("Project ID already belongs to a different brief/specification")
            self.store.db.execute(
                "INSERT OR IGNORE INTO projects(id,brief,output) VALUES (?,?,?)",
                (project_id, canonical(brief), canonical(output)),
            )
            self.store.db.executemany(
                "INSERT OR IGNORE INTO project_assets VALUES (?,?,?)",
                [(project_id, a.asset_id, canonical(a)) for a in assets],
            )

    def current(self, project_id, version=None):
        row = self.store.db.execute("SELECT * FROM projects WHERE id=?", (project_id,)).fetchone()
        if not row:
            raise ValueError("Unknown project")
        version = row["current_version"] if version is None else version
        if version == 0:
            return TimelineVersion(
                project_id=project_id,
                version=0,
                operation_id="initial",
                clips=[],
                total_frames=0,
                output=OutputSpec.model_validate_json(row["output"]),
            )
        body = self.store.db.execute(
            "SELECT body FROM timelines WHERE project=? AND version=?", (project_id, version)
        ).fetchone()
        if not body:
            raise ValueError("Unknown timeline version")
        return TimelineVersion.model_validate_json(body[0])

    def compile(self, project_id, clips, version, operation_id):
        row = self.store.db.execute(
            "SELECT brief,output FROM projects WHERE id=?", (project_id,)
        ).fetchone()
        brief = EditingBrief.model_validate_json(row[0])
        spec = OutputSpec.model_validate_json(row[1])
        if not clips or len({c.clip_id for c in clips}) != len(clips):
            raise ValueError("Timeline needs nonempty clips with unique stable IDs")
        cursor = 0
        placed = []
        dimensions = set()
        for clip in clips:
            asset = self.store.asset(clip.span.asset_id, project_id)
            dimensions.add((asset.width, asset.height))
            validate_span(asset, clip.span)
            duration = (clip.span.out_pts - clip.span.in_pts) * asset.time_base.value
            frames = round_frames(duration * Fraction(spec.fps_num, spec.fps_den))
            if frames < 1:
                raise ValueError("Clip is shorter than an output frame")
            placed.append(
                PlacedClip(
                    **clip.model_dump(),
                    output_start_frame=cursor,
                    output_end_frame=cursor + frames,
                    duration_frames=frames,
                    quantization_error_seconds=float(
                        Fraction(frames * spec.fps_den, spec.fps_num) - duration
                    ),
                )
            )
            cursor += frames
        seconds = Fraction(cursor * spec.fps_den, spec.fps_num)
        if spec.canvas_policy == "match_selected_sources" and len(dimensions) == 1:
            width, height = next(iter(dimensions))
            if width % 2 == 0 and height % 2 == 0:
                spec = spec.model_copy(update={"width": width, "height": height})
        if not Fraction(str(brief.min_seconds)) <= seconds <= Fraction(str(brief.max_seconds)):
            raise ValueError(
                f"Duration {float(seconds):.3f}s outside brief [{brief.min_seconds},{brief.max_seconds}]"
            )
        return TimelineVersion(
            project_id=project_id,
            version=version,
            operation_id=operation_id,
            clips=placed,
            total_frames=cursor,
            output=spec,
        )

    def commit(self, project_id, patch: TimelinePatch):
        with self.store.transaction():
            old = self.store.db.execute(
                "SELECT digest,version FROM operations WHERE project=? AND id=?",
                (project_id, patch.operation_id),
            ).fetchone()
            if old:
                if old[0] != digest(patch):
                    raise ValueError("operation_id reused with different content")
                return self.current(project_id, old[1])
            current = self.current(project_id)
            if patch.base_version != current.version:
                raise ValueError(f"Stale patch: expected version {current.version}")
            clips = [
                Clip.model_validate(
                    c.model_dump(
                        exclude={
                            "output_start_frame",
                            "output_end_frame",
                            "duration_frames",
                            "quantization_error_seconds",
                        }
                    )
                )
                for c in current.clips
            ]
            for op in patch.operations:
                if op.kind == "insert":
                    if op.index > len(clips):
                        raise ValueError("Insert index out of range")
                    clips.insert(op.index, op.clip.model_copy(deep=True))
                    continue
                if op.kind == "reorder":
                    by_id = {c.clip_id: c for c in clips}
                    if len(op.clip_ids) != len(clips) or set(op.clip_ids) != set(by_id):
                        raise ValueError("Reorder requires every existing clip exactly once")
                    clips = [by_id[c] for c in op.clip_ids]
                    continue
                index = next((i for i, c in enumerate(clips) if c.clip_id == op.clip_id), None)
                if index is None:
                    raise ValueError(f"Unknown clip: {op.clip_id}")
                clip = clips[index]
                if op.kind == "lock":
                    clip.locked = op.locked
                    continue
                if clip.locked:
                    raise ValueError(
                        f"Locked clip: {op.clip_id}; explicitly unlock in a prior patch"
                    )
                if op.kind == "remove":
                    clips.pop(index)
                elif op.kind == "trim":
                    clip.span = SourceSpan(
                        asset_id=clip.span.asset_id, in_pts=op.in_pts, out_pts=op.out_pts
                    )
                elif op.kind == "replace":
                    clip.span = op.span
            result = self.compile(project_id, clips, current.version + 1, patch.operation_id)
            # Manual patches can introduce previously unused sources.
            self.store.db.executemany(
                "INSERT OR IGNORE INTO project_assets SELECT ?,id,body FROM assets WHERE id=?",
                [(project_id, aid) for aid in {clip.span.asset_id for clip in clips}],
            )
            self.store.db.execute(
                "INSERT INTO timelines VALUES (?,?,?)",
                (project_id, result.version, canonical(result)),
            )
            self.store.db.execute(
                "INSERT INTO operations VALUES (?,?,?,?)",
                (project_id, patch.operation_id, digest(patch), result.version),
            )
            self.store.db.execute(
                "UPDATE projects SET current_version=? WHERE id=?", (result.version, project_id)
            )
            self.store.db.execute(
                "INSERT INTO render_queue(project,version) VALUES (?,?)",
                (project_id, result.version),
            )
            return result

    def rollback_patch(self, project_id, version, operation_id):
        """Rollback makes a new version; history is immutable and locks still apply."""
        with self.store.transaction():
            saved = self.store.db.execute(
                "SELECT target_version,body FROM rollback_patches WHERE project=? AND id=?",
                (project_id, operation_id),
            ).fetchone()
            if saved:
                if saved[0] != version:
                    raise ValueError("Rollback operation_id reused for a different target version")
                return TimelinePatch.model_validate_json(saved[1])
            current = self.current(project_id)
            target = self.current(project_id, version)
            fields = {
                "output_start_frame",
                "output_end_frame",
                "duration_frames",
                "quantization_error_seconds",
            }
            ops = [{"kind": "remove", "clip_id": c.clip_id} for c in current.clips]
            ops += [
                {"kind": "insert", "index": i, "clip": c.model_dump(exclude=fields)}
                for i, c in enumerate(target.clips)
            ]
            patch = TimelinePatch(
                base_version=current.version, operation_id=operation_id, operations=ops
            )
            self.store.db.execute(
                "INSERT INTO rollback_patches VALUES (?,?,?,?)",
                (project_id, operation_id, version, canonical(patch)),
            )
            return patch


def source_at_frame(timeline, store, frame):
    """Map an output frame to the CFR source chosen by the renderer's fps filter."""
    if not 0 <= frame < timeline.total_frames:
        raise ValueError("Output frame outside timeline")
    clip = next(c for c in timeline.clips if frame < c.output_end_frame)
    asset = store.asset(clip.span.asset_id, timeline.project_id)
    step = int(1 / asset.fps.value / asset.time_base.value)
    # fps=30 rounds each input timestamp to the nearest output tick and takes
    # the last source frame assigned to a tick at or before this frame.
    offset = frame - clip.output_start_frame
    fps = Fraction(timeline.output.fps_num, timeline.output.fps_den)
    index = ceil(Fraction(2 * offset + 1, 2) * asset.fps.value / fps) - 1
    pts = min(clip.span.out_pts - step, clip.span.in_pts + index * step)
    return {
        "output_frame": frame,
        "clip_id": clip.clip_id,
        "asset_id": asset.asset_id,
        "source_pts": pts,
        "source_seconds": float((pts - asset.start_pts) * asset.time_base.value),
    }
