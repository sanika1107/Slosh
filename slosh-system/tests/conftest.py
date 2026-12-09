"""Shared pytest set-up.

* `@pytest.mark.integration` tests need a real Kafka broker. They run only when the environment
  variable SLOSH_KAFKA holds its bootstrap address (T-3), e.g.
      SLOSH_KAFKA=localhost:9092 python -m pytest -q -m integration tests
* `@pytest.mark.slow` tests (the capture soak test) run only with --runslow.
"""
from __future__ import annotations

import os

import pytest


def pytest_addoption(parser):
    parser.addoption("--runslow", action="store_true", default=False, help="run tests marked slow")


def pytest_collection_modifyitems(config, items):
    kafka = os.environ.get("SLOSH_KAFKA")
    slow = config.getoption("--runslow")
    for item in items:
        if "integration" in item.keywords and not kafka:
            item.add_marker(pytest.mark.skip(
                reason="integration test: set SLOSH_KAFKA=localhost:9092 (a running Kafka broker) to run it"))
        if "slow" in item.keywords and not slow:
            item.add_marker(pytest.mark.skip(reason="slow soak test: run with --runslow"))
