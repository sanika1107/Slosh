"""Label and confidence extraction from model log-probabilities."""
from __future__ import annotations

import math

from slosh.llm import option_logprobs, option_probs, parse_positions


def test_letters_with_spaces_and_punctuation():
    top = [(" B", math.log(0.7)), ("A", math.log(0.2)), ("B.", math.log(0.05)), ("The", math.log(0.05))]
    best = option_logprobs(top, 4)
    assert best[1] == math.log(0.7) and best[0] == math.log(0.2)
    probs = option_probs(best)
    assert abs(sum(probs) - 1) < 1e-9
    assert abs(probs[1] - 0.7 / 0.9) < 1e-9


def test_first_position_without_letters_is_skipped():
    positions = [[("The", -0.1), ("Answer", -2.0)], [("C", -0.05), ("D", -3.0)]]
    label, conf, _ = parse_positions(positions, 4, 1.0)
    assert label == 2 and conf > 0.9


def test_out_of_range_letters_ignored():
    positions = [[("E", -0.01), ("A", -1.0)]]
    label, _, probs = parse_positions(positions, 4, 1.0)
    assert label == 0 and probs[0] == 1.0


def test_temperature_softens():
    best = [math.log(0.8), math.log(0.2), -math.inf, -math.inf]
    sharp, soft = option_probs(best, 1.0), option_probs(best, 3.0)
    assert soft[0] < sharp[0]


def test_no_letters_returns_none():
    assert parse_positions([[("Hello", -0.1)]], 4, 1.0) is None
