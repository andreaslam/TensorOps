"""Runs ONNX's official operator tests through the importer, and prints how many pass.

    python benchmarks/onnx_score.py [--device cpu] [--all]

A test passes if the shapes, the types and the values are right, within the limits that the test sets.
"""

import argparse
import collections
import re
import warnings

import numpy as np
import onnx
from onnx import TensorProto
from onnx.numpy_helper import to_array

from tensorops.device import usable
from tensorops.onnx import UnsupportedOpError, import_onnx

OUR_TYPES = {"FLOAT", "INT32", "INT64", "UINT32", "BOOL"}
CONTROL_FLOW = {"If", "Loop", "Scan", "SequenceMap"}


def official_tests():
    """Every test of a single operator. The onnx package makes them when asked."""
    from onnx.backend.test.case.node import collect_testcases

    with warnings.catch_warnings():  # It divides by 0 on purpose.
        warnings.simplefilter("ignore")
        return collect_testcases(None)


def within_reach(model) -> bool:
    """Whether a test only uses types we have, and no control flow or operators outside ONNX itself."""
    if any(o.domain not in ("", "ai.onnx") for o in model.opset_import):
        return False
    types = set()
    for v in [*model.graph.input, *model.graph.output]:
        types.add(v.type.tensor_type.elem_type if v.type.HasField("tensor_type") else None)
    for node in model.graph.node:
        if node.op_type in CONTROL_FLOW:
            return False
        types |= {a.i for a in node.attribute if node.op_type == "Cast" and a.name == "to"}
        types |= {a.t.data_type for a in node.attribute if a.HasField("t")}
    return all(t is not None and TensorProto.DataType.Name(t) in OUR_TYPES for t in types)


def run(test, device) -> tuple[str, str]:
    """`pass`, `unsupported`, `wrong` or `error`, and why."""
    try:
        model = import_onnx(test.model, device=device)
        for inputs, outputs in test.data_sets:
            inputs = [to_array(x) if isinstance(x, TensorProto) else x for x in inputs]
            got = model(dict(zip(model.input_names, inputs, strict=True)))
            for ours, want in zip(got if isinstance(got, list) else [got], outputs, strict=True):
                ours, want = ours.values, np.asarray(want)
                if (ours.shape, ours.dtype) != (want.shape, want.dtype):
                    return "wrong", f"{ours.dtype}{ours.shape}, not {want.dtype}{want.shape}"
                if not np.allclose(ours, want, rtol=test.rtol, atol=test.atol, equal_nan=True):
                    return "wrong", "values"
    except UnsupportedOpError as e:
        return "unsupported", str(e)
    except Exception as e:
        return "error", f"{type(e).__name__}: {e}"
    return "pass", ""


def score(device, tests=None) -> dict[str, tuple[str, str]]:
    return {test.name: run(test, device) for test in tests or official_tests()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", help="cpu or metal; the GPU if there is one")
    parser.add_argument("--all", action="store_true", help="list every test that does not pass")
    args = parser.parse_args()
    device = usable(args.device)
    tests = official_tests()
    results = score(device, tests)

    counts = collections.Counter(outcome for outcome, _ in results.values())
    near = [results[t.name][0] for t in tests if within_reach(t.model)]
    print(f"onnx {onnx.__version__} on {device.value}: {counts['pass']:,} of {len(tests):,} tests pass")
    print(f"of the {len(near):,} that only need our types and no control flow, {near.count('pass'):,} pass")
    print(f"wrong answers: {counts['wrong']}, errors: {counts['error']}, not supported: {counts['unsupported']}")

    missing = collections.Counter()
    for test in tests:
        if within_reach(test.model) and results[test.name][0] == "unsupported":
            why = results[test.name][1]
            other = "an opset before 12" if "opset" in why else "a setting"
            missing.update(re.findall(r"operator (\w+)", why)[:1] or [other])
    print("missing most, within reach:", ", ".join(f"{name} ({n})" for name, n in missing.most_common(12)))
    for name, (outcome, why) in results.items():
        if outcome in ("wrong", "error") or args.all and outcome != "pass":
            print(f"{outcome:12} {name}: {why.splitlines()[0]}")


if __name__ == "__main__":
    main()
