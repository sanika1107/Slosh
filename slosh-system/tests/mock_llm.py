"""TEST ONLY: a stand-in model server that speaks the Ollama and OpenAI chat APIs.

It exists so the test suite and CI can exercise the complete pipeline (Kafka, routing,
queues, deadline guard, estimator, controller) on machines without a GPU or model weights.
It is never used by the real system: for experiments and the demo, run Ollama (or vLLM /
llama.cpp server) as described in the README.

Behaviour
  * Two models. The "reference" model returns the dataset label for most items and a fixed
    wrong label for the rest (a deterministic function of the text, like greedy decoding).
    The "small" model agrees with the reference on most items, with lower confidence when it
    disagrees.
  * Service time grows with prompt length, and a shared semaphore caps how many requests run
    at once, so a burst of requests queues up exactly as it does on one GPU.
  * Responses carry log-probabilities in the same JSON shape as Ollama >= 0.12
    (top-level "logprobs" list) and the OpenAI chat-completions API.

    python tests/mock_llm.py --port 11434 --csv data/ag_news/test.csv
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import math
import pathlib
import re
import sys
import time

from aiohttp import web

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from slosh.tasks import clean_text  # noqa: E402

LETTERS = "ABCDEFGHIJKLMNOP"


def _u(text: str, salt: str) -> float:
    """A deterministic pseudo-random number in [0, 1) derived from the text."""
    h = hashlib.sha256((salt + "|" + text).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") / 2**64


class Mock:
    def __init__(self, csv_path: str | None, max_chars: int, slots: int, profiles: dict):
        self.labels: dict[str, int] = {}
        self.n_classes = 4
        if csv_path:
            with open(csv_path, encoding="utf-8", newline="") as fh:
                for row in csv.reader(fh):
                    text = clean_text(row[1] + ". " + " ".join(row[2:]), max_chars)
                    self.labels[text] = int(row[0]) - 1
        self.sem = asyncio.Semaphore(slots)
        self.profiles = profiles
        self.calls = {name: 0 for name in profiles}

    def _truth(self, text: str) -> int:
        if text in self.labels:
            return self.labels[text]
        return int(_u(text, "truth") * self.n_classes)

    def _decide(self, model: str, text: str) -> tuple[int, list[float]]:
        prof = self.profiles.get(model) or self.profiles["default"]
        truth = self._truth(text)
        ref_wrong = _u(text, "ref") > self.profiles["reference"]["accuracy"]
        ref = (truth + 1 + int(_u(text, "refw") * (self.n_classes - 1))) % self.n_classes if ref_wrong else truth
        if prof["role"] == "reference":
            label, conf = ref, 0.80 + 0.19 * _u(text, "rc")
        else:
            agrees = _u(text, model + "agree") < prof["agreement"]
            if agrees:
                label, conf = ref, 0.55 + 0.44 * _u(text, model + "c")
            else:
                label = (ref + 1 + int(_u(text, model + "w") * (self.n_classes - 1))) % self.n_classes
                conf = 0.35 + 0.45 * _u(text, model + "c")
        rest = (1.0 - conf) / (self.n_classes - 1)
        probs = [conf if c == label else rest for c in range(self.n_classes)]
        return label, probs

    async def infer(self, model: str, messages: list[dict]) -> tuple[str, list[tuple[str, float]]]:
        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        self.n_classes = max(2, len(re.findall(r"^[A-P]\. ", system, flags=re.M))) or self.n_classes
        text = re.sub(r"^[^:]*:\s*", "", user, count=1).rsplit("\nAnswer:", 1)[0]
        prof = self.profiles.get(model) or self.profiles["default"]
        service = prof["base_s"] + prof["per_char_s"] * len(system + user)
        async with self.sem:
            await asyncio.sleep(service)
        self.calls[model if model in self.calls else "default"] += 1
        label, probs = self._decide(model, text)
        top = sorted(((LETTERS[c], math.log(max(p, 1e-9))) for c, p in enumerate(probs)), key=lambda x: -x[1])
        return LETTERS[label], top

    async def ollama_chat(self, request: web.Request) -> web.Response:
        body = await request.json()
        content, top = await self.infer(body["model"], body["messages"])
        payload = {"model": body["model"], "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                   "message": {"role": "assistant", "content": content}, "done": True, "done_reason": "length"}
        if body.get("logprobs"):
            k = int(body.get("top_logprobs") or 0)
            payload["logprobs"] = [{
                "token": content, "logprob": top[0][1], "bytes": list(content.encode()),
                "top_logprobs": [{"token": t, "logprob": lp, "bytes": list(t.encode())} for t, lp in top[:k]],
            }]
        return web.json_response(payload)

    async def openai_chat(self, request: web.Request) -> web.Response:
        body = await request.json()
        content, top = await self.infer(body["model"], body["messages"])
        choice = {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "length"}
        if body.get("logprobs"):
            k = int(body.get("top_logprobs") or 0)
            choice["logprobs"] = {"content": [{
                "token": content, "logprob": top[0][1], "bytes": list(content.encode()),
                "top_logprobs": [{"token": t, "logprob": lp, "bytes": list(t.encode())} for t, lp in top[:k]],
            }]}
        return web.json_response({"id": "mock", "object": "chat.completion", "model": body["model"],
                                  "choices": [choice]})

    async def tags(self, request: web.Request) -> web.Response:
        return web.json_response({"models": [{"name": m} for m in self.profiles if m != "default"]})

    async def stats(self, request: web.Request) -> web.Response:
        return web.json_response(self.calls)


def build_app(args) -> web.Application:
    profiles = {
        args.reference: {"role": "reference", "accuracy": args.ref_accuracy, "base_s": args.ref_base_s,
                         "per_char_s": args.ref_per_char_s},
        args.small: {"role": "small", "agreement": args.small_agreement, "base_s": args.small_base_s,
                     "per_char_s": args.small_per_char_s},
    }
    profiles["default"] = profiles[args.small]
    profiles["reference"] = profiles[args.reference]
    mock = Mock(args.csv, args.max_chars, args.slots, profiles)
    app = web.Application()
    app.router.add_post("/api/chat", mock.ollama_chat)
    app.router.add_post("/v1/chat/completions", mock.openai_chat)
    app.router.add_get("/api/tags", mock.tags)
    app.router.add_get("/stats", mock.stats)
    return app


def main() -> None:
    ap = argparse.ArgumentParser(description="TEST ONLY stand-in for Ollama / OpenAI-compatible model servers.")
    ap.add_argument("--port", type=int, default=11434)
    ap.add_argument("--csv", default=str(ROOT / "data" / "ag_news" / "test.csv"))
    ap.add_argument("--max-chars", type=int, default=500)
    ap.add_argument("--slots", type=int, default=4, help="requests served at once (like OLLAMA_NUM_PARALLEL)")
    ap.add_argument("--reference", default="qwen2.5:3b")
    ap.add_argument("--small", default="qwen2.5:0.5b")
    ap.add_argument("--ref-accuracy", type=float, default=0.88)
    ap.add_argument("--ref-base-s", type=float, default=0.30)
    ap.add_argument("--ref-per-char-s", type=float, default=0.0008)
    ap.add_argument("--small-agreement", type=float, default=0.85)
    ap.add_argument("--small-base-s", type=float, default=0.05)
    ap.add_argument("--small-per-char-s", type=float, default=0.0001)
    args = ap.parse_args()
    web.run_app(build_app(args), host="127.0.0.1", port=args.port, print=lambda *_: print(
        f"[mock-llm] TEST ONLY server on http://127.0.0.1:{args.port}", flush=True))


if __name__ == "__main__":
    main()
