"""ONNX's own operator tests. They may be unsupported, but never wrong."""

import sys
from pathlib import Path

import pytest

onnx = pytest.importorskip("onnx")

from tensorops.device import default

sys.path.append(str(Path(__file__).parents[1] / "benchmarks"))
from onnx_score import score


@pytest.fixture(scope="module")
def results():
    return score(default())


def test_no_wrong_answers(results):
    assert {name: why for name, (outcome, why) in results.items() if outcome in ("wrong", "error")} == {}


@pytest.mark.skipif(not onnx.__version__.startswith("1.23."), reason="other versions have other tests")
def test_score(results):
    assert len(results) == 1884
    assert sum(outcome == "pass" for outcome, _ in results.values()) >= 1000
