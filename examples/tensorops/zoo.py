"""Runs a pretrained model from the ONNX model zoo, and compares it with ONNX Runtime.

    python examples/tensorops/zoo.py resnet50-v1-12 --image cat.jpg

The first use of a model downloads it into TensorOps' cache folder.
"""

import argparse
import hashlib
import os
import statistics
import sys
import time
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np

from tensorops.device import usable
from tensorops.onnx import import_onnx

# The commit on huggingface.co/onnxmodelzoo, and the SHA-256 of the file.
MODELS = {
    "mnist-12": (
        "1cd752f4a3d818fa215aa621c78b8a10a4a1a3a5",
        "5c688690f8bacf667d4c2074af5ad0646ca328d7ab03eccf944a65b320171bdd",
    ),
    "mobilenetv2-12": (
        "23a2a25eaaa6fcd61865414c8a1acf13dda66b7a",
        "c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5",
    ),
    "resnet50-v1-12": (
        "1f95315d8bd3b3ca2ceabe54d274e0cdf5a83bbe",
        "3f03fdef724b22947eed826f1eef1dc5c34151bb4c37d634f1db89dfa2dd1526",
    ),
}


def folder() -> Path:
    """Where the models are: next to the programs that TensorOps compiled."""
    caches = "Library/Caches" if sys.platform == "darwin" else ".cache"
    return Path(os.environ.get("TENSOROPS_CACHE") or Path.home() / caches / "tensorops") / "models"


def check(path: Path) -> None:
    """Stops if this is not exactly the file that we know."""
    _, wanted = MODELS[path.stem]
    if hashlib.sha256(path.read_bytes()).hexdigest() != wanted:
        sys.exit(f"{path} is not the file it should be. Delete it to download it again.")


def fetch(name: str) -> Path:
    path = folder() / f"{name}.onnx"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/onnxmodelzoo/{name}/resolve/{MODELS[name][0]}/{name}.onnx"
        print(f"Downloading {url}")
        # Under another name until it is complete.
        urlretrieve(url, path.with_suffix(".part"))
        path.with_suffix(".part").replace(path)
    check(path)
    return path


def picture(path, shape) -> np.ndarray:
    """A picture in the form that these models were trained on."""
    from PIL import Image

    _, channels, height, width = shape
    image = Image.open(path).convert("L" if channels == 1 else "RGB")
    if channels == 1:
        return np.asarray(image.resize((width, height)), np.float32)[None, None] / 255
    # The middle of the picture, after its shorter side was made a little longer than needed.
    scale = 256 / 224 * max(width / image.width, height / image.height)
    image = image.resize((round(image.width * scale), round(image.height * scale)))
    left, top = (image.width - width) // 2, (image.height - height) // 2
    pixels = np.asarray(image.crop((left, top, left + width, top + height)), np.float32) / 255
    pixels = (pixels - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    return pixels.astype(np.float32).transpose(2, 0, 1)[None]


def timed(run, repeats=20):
    """The result, and the milliseconds of the first run and of a typical later one."""
    times = []
    for _ in range(repeats + 1):
        start = time.perf_counter()
        out = run()
        times.append(1000 * (time.perf_counter() - start))
    return out, times[0], statistics.median(times[1:])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--device", help="cpu or metal; the GPU if there is one")
    parser.add_argument("--image", metavar="FILE", help="a picture; without one, the input is random")
    args = parser.parse_args()
    device = usable(args.device)
    path = fetch(args.model)

    import onnxruntime

    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    [like] = session.get_inputs()
    shape = (1, *like.shape[1:])
    if args.image:
        x = picture(args.image, shape)
    else:
        x = np.random.default_rng(0).normal(size=shape).astype(np.float32)
    model = import_onnx(str(path), device=device)
    ours, first, typical = timed(lambda: model(x).values)
    [theirs], _, runtime = timed(lambda: session.run(None, {like.name: x}))
    print(f"TensorOps on {device.value}: {typical:.2f} ms per image, {first:.0f} ms for the first")
    print(f"ONNX Runtime on the CPU: {runtime:.2f} ms per image")
    print(f"Largest relative difference: {np.abs(ours - theirs).max() / np.abs(theirs).max():.1e}")
    print("Most likely classes:", *np.argsort(-ours[0])[:5])


if __name__ == "__main__":
    main()
