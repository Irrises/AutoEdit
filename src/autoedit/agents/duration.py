"""Fit narrative timing on the output frame grid while preserving editorial intent."""

from fractions import Fraction
from math import ceil, floor

from ..project import round_frames


class DurationInfeasible(ValueError):
    """The brief cannot fit the current coverage or the current number of beats."""


def fit_duration(plan, brief, fps, capacities=None, total_capacity=None):
    """Only replace bounds when their joint frame interval is infeasible.

    Capacities are optimistic before retrieval and measured on accepted windows
    afterwards. The editor still validates anchors, source overlap and actual cuts.
    """

    def frames(seconds):
        return Fraction(str(seconds)) * fps

    minimum = ceil(frames(brief.min_seconds))
    maximum = floor(frames(brief.max_seconds))
    n = len(plan.beats)
    caps = [maximum] * n if capacities is None else capacities
    lower = max(n, minimum)
    upper = min(maximum, sum(caps), total_capacity if total_capacity is not None else maximum)
    if lower > upper or any(cap < 1 for cap in caps):
        raise DurationInfeasible(
            f"Brief allows [{minimum}, {maximum}] output frames at {fps} fps; "
            f"{n} beats need at least one frame each. Available coverage for this plan: "
            f"{min(sum(caps), total_capacity) if total_capacity is not None else sum(caps)} "
            f"frames, per-beat limits {caps}."
        )

    # Beat fields are floats, so a round-tripped frame boundary can be off by an ULP.
    epsilon = Fraction(1, 10**9)
    lows = [max(1, ceil(frames(b.min_seconds) - epsilon)) for b in plan.beats]
    highs = [
        min(cap, floor(frames(b.max_seconds) + epsilon))
        for b, cap in zip(plan.beats, caps, strict=True)
    ]
    if (
        all(lo <= hi for lo, hi in zip(lows, highs, strict=True))
        and sum(lows) <= upper
        and sum(highs) >= lower
    ):
        return plan

    # Reserve one frame per beat, then allocate the balance proportionally.
    # Redistribute a saturated beat's unused share among the remaining beats.
    target = max(lower, min(upper, round_frames(frames(brief.target_seconds))))
    counts = [1] * n
    weights = [frames(b.min_seconds) + frames(b.max_seconds) for b in plan.beats]
    remaining = target - n
    while remaining:
        active = [i for i in range(n) if counts[i] < caps[i]]
        weight = sum(weights[i] for i in active)
        shares = {i: remaining * weights[i] / weight for i in active}
        saturated = [i for i in active if shares[i] >= caps[i] - counts[i]]
        if saturated:
            for i in saturated:
                remaining -= caps[i] - counts[i]
                counts[i] = caps[i]
            continue
        for i in active:
            counts[i] += floor(shares[i])
        residual = target - sum(counts)
        for i in sorted(active, key=lambda j: shares[j] % 1, reverse=True)[:residual]:
            counts[i] += 1
        break

    # An integer allocation witnesses feasibility. Leave the editor the brief's
    # slack and roughly one source-cut handle per beat even for an exact total.
    beats = []
    for beat, count, cap in zip(plan.beats, counts, caps, strict=True):
        handle = max(1, round_frames(Fraction(count, 10)))
        lo = max(1, count - max(handle, target - lower))
        hi = min(cap, upper, count + max(handle, upper - target))
        beats.append(
            beat.model_copy(update={"min_seconds": float(lo / fps), "max_seconds": float(hi / fps)})
        )
    return plan.model_copy(update={"beats": beats})
