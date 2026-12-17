"""Reproduce the final five specialized NER runs on the 30 evaluation articles."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "training"))

from pipeline import TRAIN, evaluate, finalize, load_corpus, read_jsonl

CONFIG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
MODELS = CONFIG["models"]


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_file(path, expected):
    if file_hash(path) != expected:
        raise ValueError(f"{path}: SHA-256 differs from the frozen v2 file")


def setup_assets(slug, args):
    overrides = dict(args.asset)
    paths = {}
    os.environ["HF_HOME"] = str(args.cache_dir / "huggingface")
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    for label in MODELS[slug]["assets"]:
        spec = CONFIG["assets"][label]
        folder = overrides.get(label, args.cache_dir / label)
        paths[label] = folder
        for name, sha256 in spec["files"].items():
            path = folder / name
            if not path.is_file() and not (args.offline or label in overrides):
                from huggingface_hub import hf_hub_download

                hf_hub_download(spec["repo"], name, revision=spec["revision"], local_dir=folder)
            if not path.is_file():
                raise FileNotFoundError(f"{label} is missing {path}")
            verify_file(path, sha256)
    return paths


def write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        temp.write_bytes(data)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def make_predictor(slug, cfg, assets):
    import torch

    torch.set_num_threads(cfg["cpu_threads"])
    torch.set_num_interop_threads(1)
    if slug == "ruscibert":
        from ruscibert import predictor

        heads = HERE / "ruscibert-heads.npz"
        verify_file(heads, cfg["heads_sha256"])
        return predictor(cfg, assets["ruscibert"], heads)
    from backends import gliner_predictor, nuner_predictor

    if slug == "nuner-zero":
        return nuner_predictor(cfg, assets)
    torch.manual_seed(42)
    return gliner_predictor(slug, cfg, assets)


def run_model(slug, args, corpus):
    cfg = MODELS[slug]
    base = args.output / slug
    annotations_path, metrics_path = base / "annotations.jsonl", base / "metrics.json"
    if base.resolve().is_relative_to((HERE.parent / "data").resolve()):
        raise ValueError("Choose an output directory outside the published data")
    assets = setup_assets(slug, args)
    os.environ.update(
        HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS=str(cfg["cpu_threads"]), MKL_NUM_THREADS=str(cfg["cpu_threads"]),
    )
    if slug == "ruscibert":
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
    if slug == "gliner25-multi":
        sys.path.insert(0, str(args.gliner25_library))
    if slug in {"gliner", "gliner2"} and args.directml_library:
        sys.path.insert(0, str(args.directml_library))
    print(f"{slug} | loading model", flush=True)
    predict = make_predictor(slug, cfg, assets)
    output = []
    for doc in corpus:
        raw = predict(doc["text"], doc["segments"])
        # The two restored continuations were inferred separately, keeping their original batching.
        if doc["continuation"]:
            raw += predict(doc["text"], doc["continuation"])
        row = finalize(doc, raw, cfg["cap"])
        output.append(row)
        print(f"{slug} | {doc['article_id']} | {len(row['annotations'])} spans", flush=True)

    encoded = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output).encode("utf-8")
    actual = hashlib.sha256(encoded).hexdigest()
    matches = actual == cfg["published_sha256"]
    metrics = evaluate(corpus, read_jsonl(TRAIN / "astra_reference_30.jsonl"), output)
    metrics.update(model=slug, annotations_sha256=actual, matches_published=matches)
    write_atomic(annotations_path, encoded)
    write_atomic(metrics_path, (json.dumps(metrics, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(f"{slug} | SHA-256 {actual} | {'matches' if matches else 'differs from'} the published JSONL", flush=True)
    return 0 if matches else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True, help="directory for model downloads")
    parser.add_argument("--output", type=Path, required=True, help="directory for the new JSONL and metrics")
    parser.add_argument("--model", choices=MODELS, help="run one of the published models (default: all five)")
    parser.add_argument("--gliner25-library", type=Path, help="isolated GLiNER2 2.2.0 installation")
    parser.add_argument("--directml-library", type=Path, help="isolated ONNX Runtime DirectML installation")
    parser.add_argument("--offline", action="store_true", help="use only existing model files")
    parser.add_argument("--asset", action="append", default=[], metavar="NAME=PATH",
                        help="reuse a local model directory, with SHA-256 verification")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    overrides = []
    for value in args.asset:
        name, sep, path = value.partition("=")
        if not sep or name not in CONFIG["assets"] or not path:
            parser.error(f"unknown or malformed asset override: {value}")
        overrides.append((name, Path(path).resolve()))
    args.asset = overrides
    args.cache_dir = args.cache_dir.resolve()
    args.output = args.output.resolve()
    selected = (args.model,) if args.model else MODELS
    if "gliner25-multi" in selected and not (
        args.gliner25_library and (args.gliner25_library / "gliner2" / "__init__.py").is_file()
    ):
        parser.error("--gliner25-library must point to the pinned GLiNER2 2.2.0 installation")
    if args.directml_library and not (args.directml_library / "onnxruntime" / "__init__.py").is_file():
        parser.error("--directml-library must contain the onnxruntime package")
    corpus = load_corpus()
    if args.worker:
        return run_model(args.model, args, corpus)
    # Each worker gets its own runtime imports and releases model memory before the next run.
    result = 0
    for slug in selected:
        command = [sys.executable, "-B", str(HERE / "run.py"), *sys.argv[1:], "--worker"]
        if not args.model:
            command += ["--model", slug]
        status = subprocess.run(command, check=False).returncode
        if status:
            print(f"{slug} | run exited with status {status}", file=sys.stderr, flush=True)
            result = 1
    return result


if __name__ == "__main__":
    raise SystemExit(main())
