"""Run the existing KES 27 experiments or resume the archived softmax sweep."""

from argparse import ArgumentParser, Namespace
import csv
from itertools import product
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "runs_transformer_softmax_fusion_400"
AGES = ("000", "250", "500", "750")
MODELS = {
    "Vision Transformer": "vit",
    "Temporal Vanilla Transformer": "temporal",
    "FFTP Transformers": "fftp",
}
PREPROCESSING = {
    "V1 Spectrograms": "png",
    "5 Channel Spectrograms": "spectrogram",
    "5 Channel Spectrograms + Classical Features": "mixed",
}
HEADS = {"separate": "separate", "seperate": "separate", "joint": "joint"}
AGE_CHOICES = {f"LK{age}": age for age in AGES}
STANDARD_SPLITS = [(["250"], ["500"]), (["000"], ["750"])] + [
    ([age for age in AGES if age != test], [test]) for test in AGES
]
PNG_DEFAULTS = (400, 50)
TENSOR_DEFAULTS = (250, 40)


def restrict_network(event, arguments):
    if event in {
        "socket.connect", "socket.sendto", "socket.sendmsg", "socket.getaddrinfo",
        "socket.gethostbyname", "socket.gethostbyaddr", "socket.getnameinfo",
    }:
        raise OSError("Network calls are disabled during local training.")


def selections(parser, values, options, flag):
    lookup = {key.casefold(): value for key, value in options.items()}
    names = [part.strip().strip("\"'").strip() for value in values for part in value.split(",") if part.strip()]
    if not names:
        parser.error(f"{flag} requires at least one value.")
    if flag in ("--models", "--preprocessing", "--prediction-heads") and [name.casefold() for name in names] == ["all"]:
        return list(dict.fromkeys(options.values()))
    for name in names:
        if name.casefold() not in lookup:
            parser.error(f"{flag}: unknown value {name!r}. Choose from {', '.join(options)}.")
    return list(dict.fromkeys(lookup[name.casefold()] for name in names))


def parse_arguments(argv=None):
    parser = ArgumentParser(description=__doc__, epilog=(
        "List selections as separately quoted values or comma-separated values. "
        "All three models support V1 PNGs. Five-channel inputs use the existing temporal model. "
        "V1 reads the original PNGs in spectrogram/. "
        "The softmax resume preset uses the archived settings for spectrograms and spectrograms plus features. "
        "Use --protocol-v1 --help for the separate 72-run protocol."
    ))
    parser.add_argument("--models", nargs="+", metavar="MODEL", help=", ".join(MODELS))
    parser.add_argument("--preprocessing", nargs="+", metavar="INPUT", help=", ".join(PREPROCESSING))
    parser.add_argument("--train", nargs="+", metavar="LKAGE", help="ages for training and validation")
    parser.add_argument("--test", nargs="+", metavar="LKAGE", help="held-out test ages")
    parser.add_argument("--all-splits", action="store_true", help="use all four leave-one-age-out splits and both 1+1 splits")
    parser.add_argument("--reuse-png", type=Path, help="reuse matching completed PNG runs from this result directory")
    parser.add_argument("--prediction-heads", nargs="+", metavar="HEAD", help="separate (or seperate), joint")
    parser.add_argument("--max-epochs", type=int, help="override the original cap of 400 (PNG) or 250 (five-channel)")
    parser.add_argument("--patience", type=int, help="override the original patience of 50 (PNG) or 40 (five-channel)")
    parser.add_argument("--tensor-scheduler",
                        choices=("cosine", "plateau", "inverse-sqrt", "wsd-linear", "wsd-sqrt", "wsd-cosine"),
                        help="learning-rate schedule for five-channel runs (default: cosine)")
    parser.add_argument("--ema-decay", type=float, help="validate and save averaged weights for five-channel runs")
    parser.add_argument("--cosine-epochs", type=int, help="reference cosine schedule length for five-channel runs")
    parser.add_argument("--continuation-lr", type=float, help="five-channel learning rate after the reference schedule")
    parser.add_argument("--output", type=Path, help="output root for new experiments (default: runs_reproducible)")
    parser.add_argument("--plan-only", action="store_true", help="print the run plan without training")
    parser.add_argument("--resume-softmax", action="store_true", help="resume the interrupted 400-epoch softmax sweep")
    args = parser.parse_args(argv)
    selected = (args.models, args.preprocessing, args.train, args.test, args.prediction_heads)
    if args.resume_softmax:
        overrides = (args.max_epochs, args.patience, args.output, args.reuse_png, args.cosine_epochs,
                     args.continuation_lr, args.tensor_scheduler, args.ema_decay)
        if args.all_splits or any(value is not None for value in (*selected, *overrides)):
            parser.error("--resume-softmax uses the saved plan and cannot be combined with run selectors or overrides.")
        return args
    if any(value is None for value in (args.models, args.preprocessing, args.prediction_heads)):
        parser.error("--models, --preprocessing and --prediction-heads are required (each accepts all).")
    if args.all_splits and (args.train is not None or args.test is not None):
        parser.error("--all-splits cannot be combined with --train or --test.")
    if not args.all_splits and (args.train is None or args.test is None):
        parser.error("Specify --train and --test, or use --all-splits.")
    if any(value is not None and value < 1 for value in (args.max_epochs, args.patience)):
        parser.error("--max-epochs and --patience must be positive.")
    args.models = selections(parser, args.models, MODELS, "--models")
    args.preprocessing = selections(parser, args.preprocessing, PREPROCESSING, "--preprocessing")
    args.prediction_heads = selections(parser, args.prediction_heads, HEADS, "--prediction-heads")
    if args.all_splits:
        args.splits = STANDARD_SPLITS
    else:
        train = sorted(selections(parser, args.train, AGE_CHOICES, "--train"))
        test = sorted(selections(parser, args.test, AGE_CHOICES, "--test"))
        if overlap := set(train).intersection(test):
            parser.error("Train and test ages must be disjoint. Overlap: " + ", ".join("LK" + age for age in sorted(overlap)))
        args.splits = [(train, test)]
    args.output = (args.output or ROOT / "runs_reproducible").resolve()
    args.jobs = []
    args.unavailable = []
    for representation, family in product(args.preprocessing, args.models):
        if representation != "png" and family != "temporal":
            args.unavailable.append({"preprocessing": representation, "model": family})
            continue
        default_epochs, default_patience = PNG_DEFAULTS if representation == "png" else TENSOR_DEFAULTS
        for head in args.prediction_heads:
            args.jobs.append({
                "preprocessing": representation, "model": family, "head": head,
                "max_epochs": args.max_epochs or default_epochs, "patience": args.patience or default_patience,
            })
    if not args.jobs:
        parser.error("This pairing has no existing implementation. Five-channel inputs require Temporal Vanilla Transformer.")
    tensor_jobs = [job for job in args.jobs if job["preprocessing"] != "png"]
    if args.tensor_scheduler is not None and not tensor_jobs:
        parser.error("--tensor-scheduler requires a five-channel run.")
    if args.ema_decay is not None and (not tensor_jobs or not 0 < args.ema_decay < 1):
        parser.error("--ema-decay requires a five-channel run and a value in (0, 1).")
    args.tensor_scheduler = args.tensor_scheduler or "cosine"
    if (args.cosine_epochs is None) != (args.continuation_lr is None):
        parser.error("--cosine-epochs and --continuation-lr must be specified together.")
    if args.cosine_epochs is not None:
        if args.tensor_scheduler != "cosine":
            parser.error("--cosine-epochs requires cosine scheduling.")
        if not tensor_jobs or any(not 0 < args.cosine_epochs < job["max_epochs"] for job in tensor_jobs):
            parser.error("Continuation requires five-channel runs with --max-epochs above --cosine-epochs.")
        if not math.isfinite(args.continuation_lr) or not 0 < args.continuation_lr < 0.001:
            parser.error("--continuation-lr must be positive and below 0.001.")
    return args


def recording_split(dataset, train_ages, test_ages):
    import numpy as np
    from experiment import AGE_TRANSFERS, Split

    source, target = "+".join(train_ages), "+".join(test_ages)
    protocol, fold = "age-transfer", f"{source}-to-{target}"
    for name, (train_age, test_age) in AGE_TRANSFERS.items():
        if train_ages == [train_age] and test_ages == [test_age]:
            protocol = name
            break
    if len(train_ages) == 3 and len(test_ages) == 1:
        protocol, fold = "leave-one-age-out", f"test-{target}"
    train = np.flatnonzero(np.isin(dataset.age, train_ages))
    test = np.flatnonzero(np.isin(dataset.age, test_ages))
    if set(dataset.age[train]) != set(train_ages) or set(dataset.age[test]) != set(test_ages):
        raise ValueError("The selected dataset is missing a requested age.")
    return Split(protocol, fold, train, test)


def tensor_arguments(output, epochs, patience, cosine_epochs=None, continuation_lr=None, scheduler="cosine",
                     ema_decay=None):
    from run_baseline import argument_parser

    options = [
        "--output", str(output), "--epochs", str(epochs), "--patience", str(patience),
        "--batch-size", "64", "--width", "64", "--depth", "2", "--precision", "16-mixed",
        "--chicks4freeid-optimizer", "--optimizer", "muon", "--learning-rate", "0.001",
        "--weight-decay", "0.05", "--scheduler", scheduler, "--early-stop-smoothing", "5",
        "--warmup-fraction", str(min(37.5 / (cosine_epochs or epochs), 0.25)), "--validation-windows", "2",
        "--validation-gap-windows", "1", "--channel-fusion", "temporal-linear",
        "--head-dropout", "0.15", "--cache-windows", "--augment", "--augmentation-strength", "1",
    ]
    if cosine_epochs is not None:
        options += ["--cosine-epochs", str(cosine_epochs), "--continuation-lr", str(continuation_lr)]
    if ema_decay is not None:
        options += ["--ema-decay", str(ema_decay)]
    return argument_parser().parse_args(options)


def read_report(folder):
    return json.loads((folder / "run.json").read_text(encoding="utf-8"))


def write_summary(path, rows):
    with TemporaryDirectory(dir=path.parent) as folder:
        staged = Path(folder) / path.name
        with staged.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        staged.replace(path)


def run_experiments(args):
    import torch
    from experiment import Dataset
    from image_data import ImageCorpus

    if not torch.cuda.is_available():
        raise SystemExit("The saved training recipes require a CUDA device for 16-bit mixed precision.")
    torch.set_num_threads(4)
    device = torch.device("cuda")
    args.output.mkdir(parents=True, exist_ok=True)
    image_corpus = tensor_corpus = None
    if "png" in args.preprocessing:
        image_corpus = ImageCorpus(ROOT / "spectrogram")
        print(f"Decoding {sum(map(len, image_corpus.paths)):,} PNGs from {image_corpus.directory}", flush=True)
        image_corpus.decode()
    representations = [name for name in args.preprocessing if name != "png"]
    if representations and any(job["preprocessing"] != "png" for job in args.jobs):
        tensor_corpus = Dataset(ROOT / "prepared", representations)
        if any(len(source["channels"]) != 5 for source in tensor_corpus.sources.values()):
            raise ValueError("Five-channel preprocessing requires five channels in the prepared cache.")
    rows = []
    for train_ages, test_ages in args.splits:
        image_split = recording_split(image_corpus, train_ages, test_ages) if image_corpus else None
        tensor_split = recording_split(tensor_corpus, train_ages, test_ages) if tensor_corpus else None
        image_statistics = image_corpus.statistics(image_split.train) if image_split else None
        statistics = {}
        for job in args.jobs:
            row = run_job(args, job, train_ages, test_ages, image_corpus, tensor_corpus,
                          image_split, tensor_split, image_statistics, statistics, device)
            rows.append(row)
            write_summary(args.output / "summary.csv", rows)
            print(f"[{len(rows)}/{len(args.splits) * len(args.jobs)}] {row['fold']} | {job['preprocessing']} | "
                  f"{job['model']} | {job['head']} | {row['accuracy_pair']:.1%}", flush=True)


def run_job(args, job, train_ages, test_ages, image_corpus, tensor_corpus,
            image_split, tensor_split, image_statistics, statistics, device):
    from run_baseline import train_run, validation_windows
    from run_images import train_case

    representation, family, head = (job[key] for key in ("preprocessing", "model", "head"))
    epochs, patience = job["max_epochs"], job["patience"]
    if representation == "png":
        split = image_split
        relative = Path(split.protocol) / split.fold / family / head / "11"
        output = args.output / "png"
        image_args = Namespace(output=output, epochs=epochs, patience=patience, seed=11,
                               precision="16-mixed", batch_size=64, patch_size=16)
        reference = args.reuse_png / relative if args.reuse_png else None
        report, folder = train_case(image_args, image_corpus, split, image_statistics, family, head, device,
                                    reference=reference)
    else:
        split = tensor_split
        output = args.output / "tensors"
        tensor_args = tensor_arguments(output, epochs, patience, args.cosine_epochs, args.continuation_lr,
                                       args.tensor_scheduler, args.ema_decay)
        if representation not in statistics:
            windows, _ = validation_windows(tensor_args)
            statistics[representation] = tensor_corpus.channel_statistics(representation, split.train, list(windows))
        train_run(tensor_args, tensor_corpus, split, representation, "transformer", head, 11,
                  statistics[representation], device)
        folder = output / split.protocol / split.fold / representation / "transformer" / head / "11"
        report = read_report(folder)
    return {
        **job, "protocol": split.protocol, "fold": split.fold,
        "train_ages": "+".join("LK" + age for age in train_ages),
        "test_ages": "+".join("LK" + age for age in test_ages),
        "seed": 11, "epochs_completed": report["epochs_completed"],
        "selected_epoch": report["selected_checkpoint_epoch"], "test_recordings": report["test_recordings"],
        **report["metrics"], "run_directory": str(folder),
    }


def resume_softmax(plan_only):
    plan_path = ARCHIVE / "plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    cases = [case for case in plan["runs"] if case["representation"] in ("spectrogram", "mixed")]
    settings = plan["settings"][:]
    if "--raw-pca-variance" in settings:
        index = settings.index("--raw-pca-variance")
        del settings[index:index + 2]
    if plan_only:
        print(json.dumps({"settings": settings, "runs": cases}, indent=2))
        return
    # Replay the archived CLI in its original order and let the runner restore last.ckpt.
    baseline = ROOT / "virtueller_sensor" / "run_baseline.py"
    rows = []
    for index, case in enumerate(cases, 1):
        print(f"[{index}/{len(cases)}] {case['relative']} | previous accuracy "
              f"{case['previous_accuracy']:.1%}", flush=True)
        subprocess.run([
            sys.executable, "-u", str(baseline), *settings,
            "--protocols", case["protocol"], "--representations", case["representation"],
            "--tasks", case["task"],
        ], cwd=ROOT, check=True)
        report = read_report(ARCHIVE / case["relative"])
        accuracy = report["metrics"]["accuracy_pair"]
        temperature = report["selected_channel_temperature"]
        rows.append({
            "run": case["relative"], "previous_accuracy_pair": case["previous_accuracy"],
            "epochs_completed": report["epochs_completed"], "selected_epoch": report["selected_checkpoint_epoch"],
            "test_recordings": report["test_recordings"], "selected_temperature": temperature, **report["metrics"],
        })
        write_summary(ARCHIVE / "summary.csv", rows)
        print(f"[{index}/{len(cases)}] {accuracy:.1%} | {report['epochs_completed']} epochs "
              f"| T={temperature:.4f}", flush=True)


def main():
    if sys.argv[1:2] == ["--protocol-v1"]:
        from run_protocol_v1 import main as run_protocol_v1

        return run_protocol_v1(sys.argv[2:])
    args = parse_arguments()
    if args.resume_softmax:
        resume_softmax(args.plan_only)
        return
    print(json.dumps({
        "splits": [{"train_ages": ["LK" + age for age in train], "test_ages": ["LK" + age for age in test]}
                   for train, test in args.splits],
        "output": str(args.output), "seed": 11, "runs": args.jobs,
        "total_runs": len(args.jobs) * len(args.splits),
        "five_channel_schedule": {"name": args.tensor_scheduler, "cosine_epochs": args.cosine_epochs,
                                  "continuation_lr": args.continuation_lr, "ema_decay": args.ema_decay},
        "reuse_png": str(args.reuse_png.resolve()) if args.reuse_png else None,
        "unavailable_combinations": args.unavailable,
    }, indent=2), flush=True)
    if not args.plan_only:
        run_experiments(args)


if __name__ == "__main__":
    sys.addaudithook(restrict_network)
    main()
