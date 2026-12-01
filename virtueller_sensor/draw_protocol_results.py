"""Regenerate the KES 27 results PDF from the saved plan and available run artifacts."""

from argparse import ArgumentParser
from collections import Counter
import csv
from datetime import datetime
from hashlib import sha256
from itertools import product
import json
from math import ceil, floor, isclose, isfinite, log10
from pathlib import Path
import re
from statistics import mean
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
import numpy as np
from pypdf import PdfReader

from experiment import prediction_metrics


ROOT = Path(__file__).resolve().parents[1]
MODELS = {"temporal": "Temporal", "vit": "ViT", "fftp": "FFTP"}
INPUTS = {"png": "V1 PNG", "spectrogram": "5-channel STFT"}
HEADS = ("joint", "separate")
VARIANTS = tuple(product(MODELS, INPUTS, HEADS))
AGES = ("000", "250", "500", "750")
SPLITS = {"000-to-750": "LK000 → LK750", "250-to-500": "LK250 → LK500",
          **{f"test-{age}": f"Test LK{age}" for age in AGES}}
LOAO = tuple(f"test-{age}" for age in AGES)
INK, MUTED, GRID = "#172431", "#506070", "#dce4eb"
TEAL, BLUE, AMBER = "#06747b", "#33608c", "#83551e"
INPUT_COLORS = {"png": BLUE, "spectrogram": TEAL}
HEAD_STYLES = {"joint": "-", "separate": "--"}
SHADE = LinearSegmentedColormap.from_list("accuracy", ("#eef5f6", "#9fcbcd", TEAL, "#03393c"))
SETTINGS = ("250 fixed epochs · Seed 11 · Chicks4FreeID Muon + AdamW · Cosine LR 0.001 peak · "
            "37.5-epoch warmup · Augmentation strength 1.0")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validation_history(folder, epoch_cap):
    history = {}
    logs = sorted(folder.glob("csv/version_*/metrics.csv"),
                  key=lambda p: int(p.parent.name.removeprefix("version_")))
    for path in logs:
        with path.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                if row.get("val_loss") and row.get("epoch") and row.get("val_record_accuracy_pair"):
                    epoch, loss = int(row["epoch"]) + 1, float(row["val_loss"])
                    if 1 <= epoch <= epoch_cap and isfinite(loss):
                        history[epoch] = loss
    return history


def read_result(root, job, plan, plan_digest):
    folder = root / job["run_directory"]
    path = folder / "run.json"
    epoch_cap = plan["training"]["max_epochs"]
    if not path.is_file():
        history = validation_history(folder, epoch_cap)
        started = bool(history or (folder / "config.json").is_file())
        return {"state": "started" if started else "pending", "history": history}

    report = read_json(path)
    if (
        report["config"]["plan_sha256"] != plan_digest
        or any(report["config"].get(key) != value for key, value in job.items())
        or report["epochs_completed"] != epoch_cap
        or report["test_recordings"] != job["test_recordings"]
    ):
        raise ValueError(f"{folder} has a report for different run settings.")
    with (folder / "predictions.csv").open(newline="", encoding="utf-8") as file:
        predictions = list(csv.DictReader(file))
    expected = {(age[2:], int(point), *labels) for age in job["test_ages"]
                for point, labels in plan["load_points"].items()}
    actual = {(row["age"], int(row["point"]), int(row["speed_level_rpm"]), int(row["torque_level_nm"]))
              for row in predictions}
    if actual != expected or len(predictions) != len(expected):
        raise ValueError(f"{folder} has missing, duplicated or mislabeled test recordings.")
    metrics = prediction_metrics(predictions)
    for name in ("accuracy_pair", "accuracy_speed", "accuracy_torque"):
        if not isclose(metrics[name], report["metrics"][name], abs_tol=1e-10):
            raise ValueError(f"{folder} has inconsistent {name}.")
    history = {row["epoch"]: row["val_loss"] for row in report["epochs"]}
    selected = report["selected_checkpoint_epoch"]
    if (
        list(history) != list(range(1, epoch_cap + 1))
        or selected != min(history, key=history.get)
        or not isclose(history[selected], report["selected_validation_loss"], abs_tol=1e-10)
    ):
        raise ValueError(f"{folder} has inconsistent checkpoint selection.")
    return {"state": "done", "history": history, "selected": selected, "accuracy": metrics["accuracy_pair"]}


def load_results(root):
    plan = read_json(root / "plan.json")
    epoch_cap = plan["training"]["max_epochs"]
    if plan["protocol_version"] != "kes27-v1" or plan["seeds"] != [11] or epoch_cap != 250:
        raise ValueError("This report expects the 250-epoch, single-seed KES 27 protocol.")
    keys = [(job["model"], job["preprocessing"], job["head"], job["fold"]) for job in plan["runs"]]
    if len(keys) != 72 or set(keys) != {(*variant, fold) for variant in VARIANTS for fold in SPLITS}:
        raise ValueError("The plan must contain all 72 model, input, head and split combinations.")
    plan_digest = sha256(json.dumps(plan, indent=2, allow_nan=False).encode()).hexdigest()
    results = {key: read_result(root, job, plan, plan_digest)
               for key, job in zip(keys, plan["runs"])}
    snapshot = datetime.now(ZoneInfo("Europe/Berlin"))
    return results, snapshot.strftime("%d %b %Y, %H:%M") + " (Berlin time)"


def page(title, subtitle, number):
    fig = plt.figure(figsize=(297 / 25.4, 210 / 25.4), facecolor="white")
    fig.text(0.055, 0.942, title, size=22, weight="bold", color=INK, va="center")
    fig.text(0.055, 0.894, subtitle, size=9.6, color=MUTED, va="center")
    fig.add_artist(Line2D((0.055, 0.945), (0.068, 0.068), transform=fig.transFigure, color=GRID, lw=0.8))
    fig.text(0.055, 0.041, SETTINGS, size=8, color=MUTED, va="center")
    fig.text(0.945, 0.041, str(number), size=8, color=MUTED, ha="right", va="center")
    return fig


def label(result):
    if result["state"] == "started":
        return f"Epoch {max(result['history'])}/250" if result["history"] else "Started"
    return "Pending"


def cell(ax, x, y, result):
    if result["state"] == "done":
        value = result["accuracy"]
        face, edge, style = SHADE(value), "none", "-"
        text, color, weight = f"{value:.1%}", "white" if value >= 0.59 else INK, "bold"
    elif result["state"] == "started":
        face, edge, style = "#fbf1df", "#e5cb9e", "-"
        text, color, weight = label(result), AMBER, "normal"
    else:
        face, edge, style = "white", GRID, (0, (3, 2))
        text, color, weight = result.get("label", "Pending"), MUTED, "normal"
    ax.add_patch(Rectangle((x + 0.04, y + 0.07), 0.92, 0.86, facecolor=face, edgecolor=edge,
                           lw=0.8, linestyle=style))
    ax.text(x + 0.5, y + 0.5, text, va="center", ha="center", size=8.5, color=color, weight=weight)


def matrix(fig, results, folds, groups, include_mean=False):
    positions = [i + 0.31 * (i // 4) for i in range(len(VARIANTS))]
    columns = len(folds) + int(include_mean)
    ax = fig.add_axes((0.265, 0.145, 0.68, 0.61))
    ax.set(xlim=(0, columns), ylim=(positions[-1] + 1, 0))
    ax.axis("off")
    for start, count, group in groups:
        ax.plot((start + 0.045, start + count - 0.045), (-0.99, -0.99), color=GRID, lw=0.9, clip_on=False)
        ax.text(start + count / 2, -1.12, group, ha="center", va="bottom", size=9.6, color=INK, weight="bold")
    names = [SPLITS[fold] for fold in folds] + (["Four-fold mean"] if include_mean else [])
    for col, name in enumerate(names):
        ax.text(col + 0.5, -0.68, name, ha="center", va="center", size=8.7, color=INK, weight="bold")
    for i, (model, rep, head) in enumerate(VARIANTS):
        y = positions[i]
        ax.text(-0.085, y + 0.5, f"{INPUTS[rep]} · {head.capitalize()}", ha="right", va="center", size=8.3, color=INK)
        if i % 4 == 0:
            ax.text(-0.21 * columns / 0.68, (positions[i] + positions[i + 3]) / 2 + 0.5, MODELS[model],
                    ha="left", va="center", size=9.4, color=INK, weight="bold")
        row = [results[(model, rep, head, fold)] for fold in folds]
        if include_mean:
            scores = [result["accuracy"] for result in row if result["state"] == "done"]
            row.append({"state": "done", "accuracy": mean(scores)} if len(scores) == len(folds) else
                       {"state": "pending", "label": f"{len(scores)}/{len(folds)} complete"})
        for col, result in enumerate(row):
            cell(ax, col, y, result)


def overview(results, date):
    states = Counter(result["state"] for result in results.values())
    fig = page("KES 27 transformer sweep", f"{states['done']} of 72 completed · {states['started']} started · "
               f"{states['pending']} pending · Snapshot {date}", 1)
    matrix(fig, results, tuple(SPLITS), ((0, 2, "Single-age transfer"), (2, 4, "Leave one age out")))
    fig.text(0.265, 0.113, "Cells show test load-point accuracy or the latest logged training epoch. "
             "The test set contains 77 matched recordings per age.", size=8.2, color=MUTED)
    fig.text(0.265, 0.090, "Input comparison combines the number of vibration channels and preprocessing.",
             size=8.2, color=MUTED)
    return fig


def single_age(results):
    fig = page("Single-age transfer accuracy",
               "A prediction is correct when both speed and torque match the load point. Each split has 77 test recordings.", 2)
    ticks = [f"{MODELS[model]} · {INPUTS[rep]} · {head.capitalize()}" for model, rep, head in VARIANTS]
    for col, (fold, name) in enumerate(list(SPLITS.items())[:2]):
        ax = fig.add_axes((0.28 + col * 0.348, 0.15, 0.30, 0.645))
        ax.set_title(name, loc="left", size=12, weight="bold", color=INK, pad=10)
        ax.set(xlim=(0, 1.18), ylim=(len(VARIANTS) - 0.45, -0.55))
        ax.set_yticks(range(len(VARIANTS)), ticks if col == 0 else [""] * len(VARIANTS))
        ax.set_xticks(np.arange(5) / 4)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.tick_params(length=0, labelsize=8, colors=MUTED)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, lw=0.7)
        for y, (model, rep, head) in enumerate(VARIANTS):
            result = results[(model, rep, head, fold)]
            if result["state"] == "done":
                value = result["accuracy"]
                ax.barh(y, value, height=0.52, color=INPUT_COLORS[rep])
                ax.text(value + 0.02, y, f"{value:.1%}", va="center", color=INK, size=8.5)
            else:
                ax.text(0.027, y, label(result), va="center", color=MUTED, size=8.2)
    return fig


def leave_one_out(results):
    fig = page("Leave-one-age-out accuracy",
               "Each fold trains on three ages and tests on 77 matched recordings from the fourth age.", 3)
    matrix(fig, results, LOAO, ((0, 4, "Held-out age"), (4, 1, "Across folds")), include_mean=True)
    fig.text(0.265, 0.110, "The mean gives equal weight to all four test ages and appears once all four folds are complete.",
             size=8.3, color=MUTED)
    return fig


def loss_pages(results, model, number, limits):
    fig = page(f"{MODELS[model]} validation loss",
               "Smoothed loss uses a five-epoch trailing mean. Faint lines show raw loss. Dots mark the selected checkpoints.",
               number)
    axes = fig.subplots(2, 3, sharex=True, sharey=True)
    fig.subplots_adjust(left=0.088, right=0.94, top=0.794, bottom=0.167, wspace=0.24, hspace=0.38)
    for ax, (fold, name) in zip(axes.flat, SPLITS.items()):
        variants = [(rep, head, results[(model, rep, head, fold)]) for rep, head in product(INPUTS, HEADS)]
        completed = sum(result["state"] == "done" for _, _, result in variants)
        ax.set_title(name, loc="left", size=10, weight="bold", color=INK, pad=7)
        ax.set_title(f"{completed}/4 complete", loc="right", size=8, color=MUTED, pad=7)
        ax.set(xlim=(1, 250), ylim=limits, yscale="log", xticks=(1, 50, 100, 150, 200, 250))
        ax.tick_params(axis="both", labelsize=7.6, colors=MUTED, length=2)
        ax.tick_params(which="minor", length=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(GRID)
        ax.grid(axis="y", color=GRID, lw=0.55)
        if not any(result["history"] for _, _, result in variants):
            status = "Pending" if all(result["state"] == "pending" for _, _, result in variants) else "Starting"
            ax.text(0.5, 0.5, status, transform=ax.transAxes, ha="center", va="center",
                    size=10, color=MUTED, bbox={"facecolor": "white", "edgecolor": "none", "pad": 6})
            continue
        for rep, head, result in variants:
            history = result["history"]
            if not history:
                continue
            x = np.arange(1, 251)
            raw = [history.get(epoch, np.nan) for epoch in x]
            smoothed = np.full(250, np.nan)
            for epoch in history:
                window = range(max(1, epoch - 4), epoch + 1)
                if all(value in history for value in window):
                    smoothed[epoch - 1] = mean(history[value] for value in window)
            color, style = INPUT_COLORS[rep], HEAD_STYLES[head]
            ax.plot(x, raw, color=color, lw=0.55, alpha=0.24, ls=style)
            ax.plot(x, smoothed, color=color, lw=1.35, ls=style)
            if result["state"] == "done":
                selected = result["selected"]
                ax.scatter(selected, history[selected], color=color, s=22, edgecolor="white", lw=0.75, zorder=4)
    fig.text(0.037, 0.48, "Validation loss (log scale)", color=MUTED, size=9, rotation=90, va="center")
    fig.text(0.508, 0.122, "Epoch", color=MUTED, size=9, ha="center")
    handles = [
        Line2D([], [], color=INPUT_COLORS[rep], ls=HEAD_STYLES[head],
               label=f"{INPUTS[rep]} · {head.capitalize()}")
        for rep, head in product(INPUTS, HEADS)
    ]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.51, 0.092), ncol=4, frameon=False,
               fontsize=8.6, labelcolor=INK, handlelength=2.7)
    return fig


def write_pdf(path, results, date):
    positive = [loss for result in results.values() for loss in result["history"].values() if loss > 0]
    limits = (10 ** floor(log10(min(positive))), 10 ** ceil(log10(max(positive)))) if positive else (0.01, 10)
    if limits[0] == limits[1]:
        limits = (limits[0] / 10, limits[1] * 10)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        with PdfPages(staged, metadata={"Title": "KES 27 · Transformer sweep results"}) as pdf:
            figures = [overview(results, date), single_age(results), leave_one_out(results)]
            figures += [loss_pages(results, model, i, limits) for i, model in enumerate(MODELS, 4)]
            for fig in figures:
                pdf.savefig(fig)
                plt.close(fig)
        reader = PdfReader(staged)
        text = reader.pages[0].extract_text()
        counts = Counter(result["state"] for result in results.values())
        if len(reader.pages) != 6 or f"{counts['done']} of 72 completed" not in text:
            raise RuntimeError("The PDF page or run count differs from the snapshot.")
        values = Counter(re.findall(r"\d+\.\d%", text))
        expected = Counter(f"{result['accuracy']:.1%}" for result in results.values() if result["state"] == "done")
        if values != expected:
            raise RuntimeError("The overview's printed accuracies differ from the verified results.")
        if text.count("Pending") != counts["pending"] or len(
            re.findall(r"Epoch \d+/250|\bStarted\b", text)
        ) != counts["started"]:
            raise RuntimeError("The overview's printed run statuses differ from the snapshot.")
        staged.replace(path)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs_protocol_v1")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.runs / "analysis" / "KES27_Protocol_v1_Results.pdf"
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    results, snapshot = load_results(args.runs)
    write_pdf(output, results, snapshot)
    counts = Counter(result["state"] for result in results.values())
    print(f"{output}: {counts['done']} completed, {counts['started']} started, {counts['pending']} pending")


if __name__ == "__main__":
    main()
