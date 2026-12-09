"""Types shared by every stream adapter: raw events, drop counters, reconnect back-off."""
from __future__ import annotations

import collections
import random
import ssl
import sys
import time
from dataclasses import dataclass
from typing import AsyncIterator, Callable, Protocol

# Every reason an inbound message can be dropped, in the order the filters run (R-SAN-3),
# plus queue_full, which the capture tool counts when its bounded queue overflows.
DROP_REASONS = ("not_post", "no_text", "lang", "lang_missing", "reply", "too_short", "too_few_words",
                "sampled_out", "duplicate", "queue_full")


@dataclass
class RawEvent:
    text: str                  # unsanitised text of the post / edit summary
    lang: str | None           # first language tag if the source provides one
    src_ts: float | None       # source timestamp, seconds
    key: str                   # stable identifier: used only for sampling and de-duplication, never stored
    is_reply: bool = False


class Counters:
    """Inbound messages seen, kept and dropped by reason.

    Invariant (R-DATA-4): seen == kept + sum(dropped.values()) once every inbound message has
    been either dropped or passed through the pipeline.
    """

    def __init__(self) -> None:
        self.seen = 0
        self.kept = 0
        self.dropped: collections.Counter = collections.Counter()

    def drop(self, reason: str) -> None:
        if reason not in DROP_REASONS:
            raise ValueError(f"unknown drop reason {reason!r}")
        self.dropped[reason] += 1

    def as_dict(self) -> dict:
        return {"seen": self.seen, "kept": self.kept,
                "dropped": {r: int(self.dropped.get(r, 0)) for r in DROP_REASONS}}

    def balanced(self) -> bool:
        return self.seen == self.kept + sum(self.dropped.values())

    def top_drops(self, k: int = 3) -> list[tuple[str, int]]:
        return [(r, n) for r, n in self.dropped.most_common(k) if n > 0]


class Source(Protocol):
    name: str
    reconnects: int
    endpoint: str

    def events(self) -> AsyncIterator[RawEvent]:
        """Yield structurally valid events; count every inbound message in counters.seen and drop
        the others as not_post; reconnect internally; end only on cancellation."""
        ...

    def gaps(self) -> list[dict]:
        """Outages as {"start_ts", "end_ts", "resumed_with_cursor"} (Unix times)."""
        ...


class Backoff:
    """Exponential back-off with jitter (R-SRC-4).

    The delay starts at `initial_s`, doubles after every consecutive failure up to `max_s`, is
    multiplied by a random factor in [0.8, 1.2], and is reset by the adapter after 60 seconds of
    uninterrupted streaming.
    """

    RESET_AFTER_S = 60.0

    def __init__(self, initial_s: float, max_s: float, rng: random.Random | None = None):
        if initial_s <= 0 or max_s < initial_s:
            raise ValueError("capture.backoff needs 0 < initial_s <= max_s")
        self.initial_s, self.max_s = float(initial_s), float(max_s)
        self.rng = rng or random.Random()
        self.current = self.initial_s

    def next_delay(self) -> float:
        delay = self.current * self.rng.uniform(0.8, 1.2)
        self.current = min(self.current * 2.0, self.max_s)
        return delay

    def reset(self) -> None:
        self.current = self.initial_s


class GapTracker:
    """Records intervals in which the connection was down or events may have been lost.

    An outage starts at the receipt time of the last good event and ends at the receipt time of
    the first event after reconnecting. A silence longer than `silence_s` on an open connection
    (for example a network outage that TCP survives) is recorded too, because the events of that
    interval arrive late and compressed.
    """

    def __init__(self, silence_s: float):
        self.silence_s = float(silence_s)
        self.items: list[dict] = []
        self.last_good: float | None = None
        self._open: float | None = None
        self._cursor = False

    def disconnected(self, now: float) -> None:
        if self.last_good is not None and self._open is None:
            self._open = self.last_good

    def connected(self, resumed_with_cursor: bool) -> None:
        self._cursor = bool(resumed_with_cursor)

    def event(self, now: float) -> None:
        if self._open is not None:
            self.items.append({"start_ts": round(self._open, 3), "end_ts": round(now, 3),
                               "resumed_with_cursor": self._cursor})
            self._open = None
        elif self.last_good is not None and self.silence_s > 0 and now - self.last_good > self.silence_s:
            self.items.append({"start_ts": round(self.last_good, 3), "end_ts": round(now, 3),
                               "resumed_with_cursor": False})
        self.last_good = now


def client_ssl_context() -> ssl.SSLContext:
    """TLS context for the stream connections.

    The python.org builds of Python for macOS ship without root certificates until
    "Install Certificates.command" has been run; use certifi's bundle when it is installed.
    """
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


CERT_HINT = ("TLS certificate verification failed. On macOS with the python.org installer run "
             "'/Applications/Python 3.x/Install Certificates.command', or run: pip install certifi")


def stderr_log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


Clock = Callable[[], float]
DEFAULT_CLOCK: Clock = time.time
