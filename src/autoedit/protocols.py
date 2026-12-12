"""Wire formats supported by the model client. Budgeting and retries live in models."""

import base64
from pathlib import Path


class OutputTruncated(ValueError):
    """The provider explicitly reported that the response reached its token limit."""


def build_request(backend, instructions, text, schema, evidence, max_tokens):
    content = [{"type": "text", "text": text}]
    for frame in evidence:
        content.extend(
            [
                {
                    "type": "text",
                    "text": f"Observed frame: actual_pts={frame.actual_pts}; evidence={Path(frame.path).name}",
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/jpeg;base64,"
                        + base64.b64encode(Path(frame.path).read_bytes()).decode()
                    },
                },
            ]
        )
    fmt = {"name": schema.__name__, "strict": True, "schema": schema.model_json_schema()}
    payload = {
        "model": backend["model"],
        "temperature": 0,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": instructions},
            {"role": "user", "content": content},
        ],
        "response_format": {"type": "json_schema", "json_schema": fmt},
        **backend["extras"],
    }
    path = "/chat/completions"
    if backend["protocol"] == "responses":
        converted = []
        for item in content:
            if item["type"] == "text":
                converted.append({"type": "input_text", "text": item["text"]})
            else:
                converted.append({"type": "input_image", "image_url": item["image_url"]["url"]})
        payload = {
            "model": backend["model"],
            "instructions": instructions,
            "input": [{"role": "user", "content": converted}],
            "max_output_tokens": max_tokens,
            "text": {"format": {"type": "json_schema", **fmt}},
        }
        path = "/responses"
    return path, payload


def response_text(protocol, body):
    if not isinstance(body, dict):
        raise ValueError("Expected an object in the model response")
    if (body.get("incomplete_details") or {}).get("reason") == "max_output_tokens":
        raise OutputTruncated("Response exhausted the output budget before returning complete JSON")
    if protocol == "chat_completions":
        choices = body.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ValueError("Missing chat completion choice")
        choice = choices[0]
        if choice.get("finish_reason") == "length":
            raise OutputTruncated("Structured output exceeded output token budget")
        message = choice.get("message")
        text = message.get("content") if isinstance(message, dict) else None
    else:
        if body.get("status") not in (None, "completed"):
            raise ValueError("Incomplete model response")
        output = body.get("output")
        if not isinstance(output, list):
            raise ValueError("Missing response output")
        text = "".join(
            item["text"]
            for entry in output
            if isinstance(entry, dict) and isinstance(entry.get("content"), list)
            for item in entry["content"]
            if isinstance(item, dict)
            and item.get("type") == "output_text"
            and isinstance(item.get("text"), str)
        )
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Model returned no structured text")
    return text
