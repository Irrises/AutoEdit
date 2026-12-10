"""Condensed observations shared by planning and retrieval."""


def overview(ordered, limit=24):
    """Sample across the source timeline when the index exceeds one prompt."""
    if len(ordered) <= limit:
        return ordered
    return [ordered[i * (len(ordered) - 1) // (limit - 1)] for i in range(limit)]


def compact(memory):
    return {
        "memory_id": memory.memory_id,
        "span": memory.span.model_dump(),
        "description": memory.observation.description[:650],
        "uncertainties": memory.observation.uncertainties,
    }
