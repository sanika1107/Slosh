"""Connectors to public text streams (Bluesky Jetstream, Wikimedia recent changes).

Every adapter yields `RawEvent`s; `pipeline.Pipeline` filters, sanitises, thins and
de-duplicates them. Author identities never leave this package: the stable key of an event
is used for one hash (sampling and de-duplication) and then discarded.
"""
from __future__ import annotations

from .base import Counters, RawEvent, Source

__all__ = ["Counters", "RawEvent", "Source", "make_source", "TASK_HINTS"]

TASK_HINTS = {"bluesky": "bluesky_topic", "wikipedia": "wiki_edit_type"}


def make_source(cfg: dict, session, counters: Counters, log=None):
    """Build the adapter named by capture.source from the configuration."""
    cap = cfg["capture"]
    common = dict(
        counters=counters,
        user_agent=str(cap["user_agent"]),
        stall_timeout_s=float(cap["stall_timeout_s"]),
        gap_silence_s=float(cap["gap_silence_s"]),
        backoff_initial_s=float(cap["backoff"]["initial_s"]),
        backoff_max_s=float(cap["backoff"]["max_s"]),
    )
    if log is not None:
        common["log"] = log
    if cap["source"] == "bluesky":
        from .bluesky import BlueskySource

        b = cap["bluesky"]
        return BlueskySource(session, list(b["hosts"]), collection=str(b["collection"]),
                             rewind_s=float(cap["rewind_s"]), **common)
    if cap["source"] == "wikipedia":
        from .wikipedia import WikipediaSource

        w = cap["wikipedia"]
        return WikipediaSource(session, str(w["url"]), wiki=str(w["wiki"]), namespaces=list(w["namespaces"]),
                               include_bots=bool(w["include_bots"]), include_types=list(w["include_types"]),
                               **common)
    raise ValueError(f"capture.source must be 'bluesky' or 'wikipedia', got {cap['source']!r}")
