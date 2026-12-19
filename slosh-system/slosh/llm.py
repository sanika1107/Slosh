"""Tiers 2 and 3: LLM classification through Ollama or any OpenAI-compatible server.

Each option is presented as a capital letter (A, B, C, ...). The model generates one
token; the label is the letter with the highest log-probability among the top
alternatives at the first position that contains an option letter, and the
confidence is that letter's probability renormalized over the option letters.
Greedy decoding makes the reference label a deterministic function of the text.

Servers that return no log-probabilities (e.g. Ollama Cloud) are used with `logprobs: false`:
the model writes a short answer, the first option letter in it is the label, and its
confidence is 1.0. The small LLM then never defers to the reference model on low confidence;
see docs/deviations.md.
"""
from __future__ import annotations

import asyncio
import math
import re
import time
from dataclasses import dataclass

import aiohttp

from .tasks import Task

LETTERS = "ABCDEFGHIJKLMNOP"


@dataclass
class LLMResult:
    label: int
    conf: float
    probs: list[float] | None
    latency: float
    ok: bool
    error: str | None = None


def system_prompt(task: Task) -> str:
    options = "\n".join(f"{LETTERS[i]}. {name}" for i, name in enumerate(task.labels))
    return (
        f"You are a precise text classifier. {task.instruction}\n"
        f"Options:\n{options}\n"
        "Reply with only the single capital letter of the correct option."
    )


def user_prompt(task: Task, text: str) -> str:
    return f"{task.unit[0].upper() + task.unit[1:]}: {text}\nAnswer:"


def option_logprobs(top: list[tuple[str, float]], n_classes: int) -> list[float]:
    """Best log-probability for each option letter among the alternatives at one position."""
    best = [-math.inf] * n_classes
    valid = LETTERS[:n_classes]
    for token, logprob in top:
        t = token.strip().rstrip(".:)").lstrip("(").strip()
        if len(t) == 1 and t in valid:
            i = valid.index(t)
            best[i] = max(best[i], float(logprob))
    return best


def option_probs(best: list[float], temperature: float = 1.0) -> list[float] | None:
    finite = [b for b in best if b > -math.inf]
    if not finite:
        return None
    m = max(finite)
    weights = [math.exp((b - m) / temperature) if b > -math.inf else 0.0 for b in best]
    total = sum(weights)
    return [w / total for w in weights]


def parse_positions(positions: list[list[tuple[str, float]]], n_classes: int, temperature: float):
    for top in positions:
        probs = option_probs(option_logprobs(top, n_classes), temperature)
        if probs is not None:
            label = max(range(n_classes), key=probs.__getitem__)
            return label, probs[label], probs
    return None


class LLMClient:
    def __init__(self, tier_cfg: dict, task: Task, session: aiohttp.ClientSession | None = None,
                 temperature: float = 1.0):
        self.cfg = tier_cfg
        self.task = task
        self.session = session
        self.temperature = temperature
        self.system = system_prompt(task)
        base = tier_cfg["base_url"].rstrip("/")
        if tier_cfg["backend"] == "ollama":
            self.url = base + "/api/chat"
        elif tier_cfg["backend"] == "openai":
            self.url = base + ("/chat/completions" if base.endswith("/v1") else "/v1/chat/completions")
        else:
            raise ValueError("models.<tier>.backend must be 'ollama' or 'openai'")

    @property
    def name(self) -> str:
        return self.cfg["model"]

    def _messages(self, text: str) -> list[dict]:
        return [{"role": "system", "content": self.system}, {"role": "user", "content": user_prompt(self.task, text)}]

    @property
    def uses_logprobs(self) -> bool:
        return bool(self.cfg.get("logprobs", True))

    def _text_positions(self, answer: str) -> list[list[tuple[str, float]]]:
        """A text answer as one position holding its first option letter with probability 1."""
        valid = LETTERS[: self.task.n_classes]
        for m in re.finditer(r"[A-Z]", answer or ""):
            ch = m.group(0)
            before = answer[m.start() - 1] if m.start() else " "
            after = answer[m.end()] if m.end() < len(answer) else " "
            if ch in valid and not before.isalpha() and not after.isalpha():
                return [[(ch, 0.0)]]
        return []

    async def _request(self, text: str) -> list[list[tuple[str, float]]]:
        c = self.cfg
        if not self.uses_logprobs:
            return self._text_positions(await self._request_text(text))
        timeout = aiohttp.ClientTimeout(total=float(c["timeout_s"]))
        headers = {"Authorization": f"Bearer {c['api_key']}"} if c.get("api_key") else {}
        if c["backend"] == "ollama":
            payload = {
                "model": c["model"],
                "messages": self._messages(text),
                "stream": False,
                "logprobs": True,
                "top_logprobs": 20,
                "keep_alive": c.get("keep_alive", "60m"),
                "options": {"temperature": 0, "num_predict": int(c.get("max_tokens", 1)), "seed": 0},
            }
        else:
            payload = {
                "model": c["model"],
                "messages": self._messages(text),
                "max_tokens": int(c.get("max_tokens", 1)),
                "temperature": 0,
                "logprobs": True,
                "top_logprobs": 20,
            }
        async with self.session.post(self.url, json=payload, headers=headers, timeout=timeout) as resp:
            if resp.status != 200:
                body = (await resp.text())[:300]
                raise RuntimeError(f"HTTP {resp.status} from {self.url}: {body}")
            data = await resp.json()
        if c["backend"] == "ollama":
            entries = data.get("logprobs") or []
            return [[(t["token"], t["logprob"]) for t in (e.get("top_logprobs") or [e])] for e in entries]
        content = ((data.get("choices") or [{}])[0].get("logprobs") or {}).get("content") or []
        return [[(t["token"], t["logprob"]) for t in (e.get("top_logprobs") or [e])] for e in content]

    async def _request_text(self, text: str) -> str:
        c = self.cfg
        timeout = aiohttp.ClientTimeout(total=float(c["timeout_s"]))
        headers = {"Authorization": f"Bearer {c['api_key']}"} if c.get("api_key") else {}
        n = int(c.get("max_tokens", 4))
        if c["backend"] == "ollama":
            payload = {"model": c["model"], "messages": self._messages(text), "stream": False, "think": False,
                       "options": {"temperature": 0, "num_predict": n, "seed": 0}}
        else:
            payload = {"model": c["model"], "messages": self._messages(text), "max_tokens": n, "temperature": 0}
        async with self.session.post(self.url, json=payload, headers=headers, timeout=timeout) as resp:
            if resp.status != 200:
                body = (await resp.text())[:300]
                raise RuntimeError(f"HTTP {resp.status} from {self.url}: {body}")
            data = await resp.json()
        if c["backend"] == "ollama":
            return (data.get("message") or {}).get("content") or ""
        return ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""

    async def classify(self, text: str, retries: int = 2) -> LLMResult:
        error = None
        latency = 0.0
        for attempt in range(retries + 1):
            start = time.perf_counter()
            try:
                positions = await self._request(text)
                latency = time.perf_counter() - start
                parsed = parse_positions(positions, self.task.n_classes, self.temperature)
                if parsed is None:
                    return LLMResult(-1, 0.0, None, latency, False, "no option letter among the top tokens")
                label, conf, probs = parsed
                return LLMResult(label, conf, probs, latency, True)
            except (aiohttp.ClientError, asyncio.TimeoutError, RuntimeError, KeyError, ValueError) as exc:
                latency = time.perf_counter() - start
                error = f"{type(exc).__name__}: {exc}"
                if attempt < retries:
                    await asyncio.sleep(0.5 * (attempt + 1))
        return LLMResult(-1, 0.0, None, latency, False, error)

    async def check(self) -> LLMResult:
        """Fail early, with an actionable message, if the server cannot do what SLOSH needs."""
        sample = {
            "ag_news": "Manchester United beat Arsenal 2-1 in the Premier League on Sunday.",
            "tweet_sentiment": "I love this new phone, best purchase all year!",
            "imdb": "A wonderful film with brilliant acting and a moving story.",
            "bluesky_topic": "What a goal! The final whistle blows and the home side wins 2-1.",
            "wiki_edit_type": "fixed typo in the second paragraph",
        }.get(self.task.name, "This is a test.")
        try:
            positions = await self._request(sample)
        except Exception as exc:  # noqa: BLE001 - re-raised with context
            hint = ""
            if "404" in str(exc) and self.cfg["backend"] == "ollama":
                hint = f"\n  Is the model pulled? Run: ollama pull {self.cfg['model']}"
            if isinstance(exc, aiohttp.ClientConnectorError):
                hint = f"\n  Nothing is listening at {self.cfg['base_url']}. Is the model server running?"
            raise RuntimeError(f"Model '{self.name}' failed its health check: {exc}{hint}") from exc
        if not positions and not self.uses_logprobs:
            raise RuntimeError(
                f"Model '{self.name}' did not answer with an option letter. Use an instruction-following, "
                "non-reasoning model, or raise models.<tier>.max_tokens."
            )
        if not positions:
            raise RuntimeError(
                f"Model server for '{self.name}' returned no log-probabilities. SLOSH needs them for confidence "
                "scores. Upgrade Ollama to a recent release, or use a server that supports logprobs "
                "(vLLM, llama.cpp server), or set models.<tier>.logprobs: false."
            )
        if parse_positions(positions, self.task.n_classes, 1.0) is None:
            tokens = [t for t, _ in positions[0][:8]]
            raise RuntimeError(
                f"Model '{self.name}' did not answer with an option letter (top tokens: {tokens}). "
                "Use an instruction-tuned, non-reasoning model such as qwen2.5:3b, or raise max_tokens."
            )
        return await self.classify(sample)
