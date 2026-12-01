"""Use two independent GPU workers for the saved KES 27 protocol."""

import sys

from run_experiments import restrict_network

sys.addaudithook(restrict_network)

from argparse import ArgumentParser, SUPPRESS
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from time import sleep, strftime

from filelock import FileLock

from run_experiments import ROOT, recording_split
from run_protocol_v1 import DATA_WINDOWS, EPOCHS, METRICS, build_plan, load_corpora, summarize, train_run

from models import IMAGE_MODELS
import torch


def read_plan(output):
    return json.loads((output / "plan.json").read_text(encoding="utf-8"))


def plan_hash(plan):
    return sha256(json.dumps(plan, indent=2, allow_nan=False).encode()).hexdigest()


def finished_job(output, job, fingerprint):
    folder = output / job["run_directory"]
    path = folder / "run.json"
    if not path.is_file():
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    config = report["config"]
    if (fingerprint != config["plan_sha256"]
            or any(config.get(key) != value for key, value in job.items())
            or report["epochs_completed"] != EPOCHS
            or report["test_recordings"] != job["test_recordings"]
            or not all((folder / name).is_file()
                       for name in ("model.pt", "predictions.csv", "checkpoints/best.ckpt", "checkpoints/last.ckpt"))):
        raise ValueError(f"Inconsistent completed run in {folder}")
    return {
        **{key: job[key] for key in ("protocol", "fold", "preprocessing", "model", "head", "seed",
                                     "parameters", "test_recordings", "run_directory")},
        "train_ages": "+".join(job["train_ages"]), "test_ages": "+".join(job["test_ages"]),
        "epochs_completed": report["epochs_completed"], "selected_epoch": report["selected_checkpoint_epoch"],
        **{metric: report["metrics"][metric] for metric in METRICS},
    }


def worker(output, indices):
    plan = read_plan(output)
    fingerprint = plan_hash(plan)
    torch.set_num_threads(4)
    corpora = load_corpora()
    if any(plan["runs"][index]["preprocessing"] == "png" for index in indices):
        corpora["png"].decode()
    stats = {}
    device = torch.device("cuda")
    for index in indices:
        job = plan["runs"][index]
        rep = job["preprocessing"]
        corpus = corpora[rep]
        train_ages = [age[2:] for age in job["train_ages"]]
        test_ages = [age[2:] for age in job["test_ages"]]
        split = recording_split(corpus, train_ages, test_ages)
        key = rep, tuple(train_ages)
        if key not in stats:
            windows = DATA_WINDOWS[rep]["train"]
            stats[key] = (corpus.statistics(split.train, windows) if rep == "png" else
                          corpus.channel_statistics(rep, split.train, list(windows)))
        print(f"[{index + 1}/{plan['total_runs']}] {job['run_directory']}", flush=True)
        train_run(job, corpus, split, stats[key], output, fingerprint, device)


def train_parallel(output, workers):
    path = output / "plan.json"
    if not path.is_file():
        raise ValueError("The parallel runner requires an existing approved plan.json.")
    if not torch.cuda.is_available():
        raise SystemExit("The approved protocol requires CUDA.")
    with FileLock(output / ".training.lock", timeout=0):
        plan = read_plan(output)
        if build_plan(load_corpora(), plan["seeds"], output) != plan:
            raise ValueError("The saved plan, data and training source do not match.")
        fingerprint = plan_hash(plan)
        runtime = {
            "device": torch.cuda.get_device_name(0), "cudnn": torch.backends.cudnn.version(),
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        }
        if json.loads((output / "runtime.json").read_text(encoding="utf-8")) != runtime:
            raise ValueError("The saved CUDA runtime does not match.")
        jobs = plan["runs"]
        completed = {}

        def collect(indices):
            previous = len(completed)
            for index in indices:
                if index not in completed and (result := finished_job(output, jobs[index], fingerprint)) is not None:
                    completed[index] = result
            if len(completed) != previous:
                summarize(output, [completed[index] for index in sorted(completed)], plan["seeds"])
                print(f"{len(completed)}/{len(jobs)} completed", flush=True)

        collect(range(len(jobs)))
        console = output / "console"
        console.mkdir(exist_ok=True)
        stamp = strftime("%Y%m%d-%H%M%S")
        for family in IMAGE_MODELS:
            pending = [i for i, job in enumerate(jobs) if job["model"] == family and i not in completed]
            processes = []
            try:
                for slot in range(min(workers, len(pending))):
                    indices = pending[slot::workers]
                    log = console / f"parallel-{stamp}-{family}-{slot + 1}.log"
                    options = [sys.executable, "-u", str(Path(__file__).resolve()), "--output", str(output),
                               "--worker-indices", *map(str, indices)]
                    with log.open("x", encoding="utf-8") as stream:
                        process = subprocess.Popen(options, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
                    processes.append((process, log))
                    print(f"{family} worker {slot + 1}: {log}", flush=True)
                while any(process.poll() is None for process, _ in processes):
                    sleep(2)
                    collect(pending)
                collect(pending)
                for process, log in processes:
                    if process.returncode:
                        raise RuntimeError(f"Training worker exited with code {process.returncode}. See {log}")
                if any(index not in completed for index in pending):
                    raise RuntimeError(f"{family} worker exited before all its results were written.")
            finally:
                for process, _ in processes:
                    if process.poll() is None:
                        process.terminate()
                for process, _ in processes:
                    process.wait()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs_protocol_v1")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--worker-indices", nargs="+", type=int, help=SUPPRESS)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.worker_indices is None:
        train_parallel(output, args.workers)
    else:
        worker(output, args.worker_indices)


if __name__ == "__main__":
    main()
