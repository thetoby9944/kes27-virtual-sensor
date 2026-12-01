"""Train the frozen protocol v1, or print its plan. Completed runs are skipped and interrupted runs resume."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # Required for deterministic cuBLAS kernels.

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import torch

from data import PngCorpus, SpectrogramCache
from protocol import DATA_WINDOWS, SPLITS, build_plan
from training import train_run, write_json


ROOT = Path(__file__).resolve().parents[1]


def load_corpora(data_root):
    return {"png": PngCorpus(data_root / "spectrogram"), "spectrogram": SpectrogramCache(data_root / "prepared")}


def run(plan, corpora, output, shard, shards):
    if not torch.cuda.is_available():
        raise SystemExit("The protocol trains on a CUDA GPU with 16-bit mixed precision.")
    torch.set_num_threads(4)
    output.mkdir(parents=True, exist_ok=True)
    for name, expected in (("plan.json", plan), ("runtime.json", {
        "device": torch.cuda.get_device_name(0), "cudnn": torch.backends.cudnn.version(),
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
    })):
        path = output / name
        if path.exists() and json.loads(path.read_text(encoding="utf-8")) != expected:
            raise ValueError(f"{path} differs from this code, data or GPU. Choose a fresh output directory.")
        write_json(path, expected)
    plan_sha256 = sha256(json.dumps(plan, indent=2, allow_nan=False).encode()).hexdigest()

    jobs = plan["runs"][shard - 1::shards]
    if any(job["preprocessing"] == "png" for job in jobs):
        corpora["png"].decode()
    splits = {split.fold: split for split in SPLITS}
    statistics = {}
    for job in jobs:
        rep, split = job["preprocessing"], splits[job["fold"]]
        corpus = corpora[rep]
        train, test = split.recordings(corpus)
        if (rep, split.fold) not in statistics:
            statistics[rep, split.fold] = corpus.statistics(train, DATA_WINDOWS[rep]["train"])
        print(f"[{plan['runs'].index(job) + 1}/{plan['total_runs']}] {job['run_directory']}", flush=True)
        train_run(job, corpus, train, test, statistics[rep, split.fold], output, plan_sha256, torch.device("cuda"))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT, help="folder containing spectrogram/ and prepared/")
    parser.add_argument("--output", type=Path, default=ROOT / "runs_protocol_v1")
    parser.add_argument("--plan-only", action="store_true", help="print the plan without training")
    parser.add_argument("--shard", default="1/1", metavar="K/N",
                        help="train every N-th run starting at run K, e.g. 1/2 and 2/2 in two processes")
    args = parser.parse_args()
    shard, shards = map(int, args.shard.split("/"))
    if not 1 <= shard <= shards:
        parser.error("--shard must be K/N with 1 <= K <= N.")
    corpora = load_corpora(args.data.resolve())
    plan = build_plan(corpora, args.output.resolve())
    if args.plan_only:
        print(json.dumps(plan, indent=2, allow_nan=False))
    else:
        run(plan, corpora, args.output.resolve(), shard, shards)


if __name__ == "__main__":
    main()
