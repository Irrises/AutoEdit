"""Serve CLIP Top-K and TSPO scoring from a local TSPO checkout and checkpoint."""

import argparse
import base64
import io
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from math import ceil
from pathlib import Path

from PIL import Image


def query_windows(tokenizer, query, section_starts, limit):
    """Return lossless CLIP input IDs and half-open ranges in the unpadded query."""
    if not isinstance(query, str) or not query.strip() or limit < 3:
        raise ValueError("Expected a nonempty query and room for CLIP start/end tokens")
    if (
        not isinstance(section_starts, list)
        or any(type(i) is not int or not 0 < i < len(query) for i in section_starts)
        or sorted(set(section_starts)) != section_starts
    ):
        raise ValueError("Invalid query section offsets")

    def encode(text):
        return tokenizer(text, add_special_tokens=False, truncation=False, verbose=False)[
            "input_ids"
        ]

    bos, eos = tokenizer.bos_token_id, tokenizer.eos_token_id
    capacity = limit - 2
    ids = encode(query)
    if not ids or eos in ids or bos in ids:
        raise ValueError("Expected ordinary CLIP query text without control tokens")
    parts = [ids]
    if len(ids) > capacity and section_starts:
        bounds = [0, *section_starts, len(query)]
        split = [encode(query[a:b]) for a, b in zip(bounds, bounds[1:])]
        # A tokenizer can merge across a proposed boundary. Never change the token stream.
        if [token for part in split for token in part] == ids:
            parts = [part for part in split if part]

    windows, spans, groups = [], [], []
    offset = 0
    overlap = min(8, capacity // 4)
    for part in parts:
        # Balance window lengths so that the last word never gets a window of its own.
        width = len(part) - overlap
        count = max(1, ceil(width / (capacity - overlap)))
        if len(windows) + count > 256:
            raise ValueError("Query exceeds 256 text windows. Split the brief before ranking.")
        for i in range(count):
            start = offset + i * width // count
            end = offset + (i + 1) * width // count + overlap
            spans.append([start, end])
            windows.append({"input_ids": [bos, *ids[start:end], eos]})
        groups.append(count)
        offset += len(part)
    return windows, {
        "max_length": limit,
        "input_tokens": len(ids) + 2,
        "content_tokens": len(ids),
        "covered_tokens": offset,
        "windows": spans,
        "windows_per_section": groups,
    }


def make_ranker(source, weights, device, *, with_details=False):
    import torch
    from safetensors.torch import load_file
    from transformers import CLIPConfig, CLIPProcessor

    sys.path.insert(0, str(source.resolve()))
    from model.temporal_agent import TSPOModel

    model = TSPOModel(CLIPConfig.from_pretrained(weights))
    model.load_state_dict(load_file(str(weights / "model.safetensors")), strict=True)
    model = model.eval().float().to(device)
    processor = CLIPProcessor.from_pretrained(weights)
    tokenizer = processor.tokenizer
    limit = min(tokenizer.model_max_length, model.config.text_config.max_position_embeddings)

    def features(value):
        return getattr(value, "pooler_output", value)

    @torch.inference_mode()
    def rank(request):
        images = request["images"]
        k = request["k"]
        strategy = request["strategy"]
        if strategy not in {"clip_topk", "tspo"} or not 1 <= k <= len(images) <= 256:
            raise ValueError("Invalid strategy, evidence budget, or candidate pool")
        windows, coverage = query_windows(
            tokenizer, request["query"], request.get("section_starts", []), limit
        )
        texts = []
        for offset in range(0, len(windows), 16):
            tokens = tokenizer.pad(
                windows[offset : offset + 16], padding=True, return_tensors="pt"
            ).to(device)
            texts.append(features(model.get_text_features(**tokens)))
        sections = torch.cat(texts).split(coverage["windows_per_section"])

        batches = []
        for offset in range(0, len(images), 16):
            batch = []
            for encoded in images[offset : offset + 16]:
                with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as frame:
                    batch.append(frame.convert("RGB"))
            inputs = processor.image_processor(images=batch, return_tensors="pt").to(device)
            batches.append(features(model.get_image_features(**inputs)))
        visual = torch.cat(batches)
        # A source may only match one shot. Pool windows within each section, then
        # take each frame's best section score under one shared k-frame budget.
        scores = []
        for section in sections:
            text = (
                section
                if len(section) == 1
                else torch.nn.functional.normalize(section).mean(0, keepdim=True)
            )
            score = torch.nn.functional.cosine_similarity(visual, text, dim=-1)
            if strategy == "tspo":
                _, score = model.temporal_sampling(visual, text, score, "topk", 12, k)
            scores.append(score)
        matrix = torch.stack(scores)
        if not torch.isfinite(matrix).all():
            raise ValueError("Non-finite frame scores")
        # Different descriptions have different score baselines. Compare a frame's
        # lift over the other candidates for that description, not raw logits.
        if len(scores) > 1:
            matrix = matrix - matrix.mean(dim=1, keepdim=True)
        best = matrix.amax(dim=0)
        indices = best.topk(k).indices.sort().values.tolist()
        if with_details:
            coverage["aggregation"] = "centered_max" if len(scores) > 1 else "single"
            coverage["section_best_indices"] = matrix.argmax(dim=1).tolist()
            return {"indices": indices, "query_coverage": coverage}
        return indices

    return rank


def serve(rank, port):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, data):
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self.reply(200, {"ready": True})
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/select":
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 32 * 1024**2:
                    self.send_error(413)
                    return
                result = rank(json.loads(self.rfile.read(size)))
            except (ValueError, KeyError, TypeError, OSError) as exc:
                self.reply(400, {"error": str(exc)})
                return
            self.reply(200, result if isinstance(result, dict) else {"indices": result})

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="TSPO checkout with model/")
    parser.add_argument("--weights", type=Path, required=True, help="Merged TSPO checkpoint")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--port", type=int, default=18319)
    args = parser.parse_args()
    serve(make_ranker(args.source, args.weights, args.device, with_details=True), args.port)
