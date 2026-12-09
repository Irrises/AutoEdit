"""Condensed observations shared by planning and retrieval."""


def compact(memory):
    return {
        "memory_id": memory.memory_id,
        "span": memory.span.model_dump(),
        "description": memory.observation.description[:650],
        "uncertainties": memory.observation.uncertainties,
    }
