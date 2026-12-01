"""Display the saved KES 27 training metrics in a local TensorBoard."""

from argparse import ArgumentParser
import csv
from datetime import datetime
import json
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep, time
from urllib.request import build_opener, ProxyHandler
import webbrowser

from filelock import FileLock, Timeout
from tensorboard import program
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary, SummaryMetadata
from tensorboard.compat.proto.tensor_pb2 import TensorProto
from tensorboard.compat.proto.tensor_shape_pb2 import TensorShapeProto
from tensorboard.plugins.text.plugin_data_pb2 import TextPluginData
from tensorboard.summary.writer.event_file_writer import EventFileWriter


ROOT = Path(__file__).resolve().parents[1]
MODELS = {"temporal": "Temporal", "vit": "ViT", "fftp": "FFTP"}
INPUTS = {"png": "V1 PNG", "spectrogram": "Fünf-Kanal-STFT"}
METRICS = {
    "train_loss_epoch": "loss/training",
    "val_loss": "loss/validation",
    "val_loss_smoothed": "loss/validation_mean_5",
    "val_record_accuracy_pair": "validation/load_point_accuracy",
    "val_record_accuracy_speed": "validation/speed_accuracy",
    "val_record_accuracy_torque": "validation/torque_accuracy",
}


def read_metrics(files):
    history = {}
    for path in files:
        with path.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                if not row.get("epoch") or None in row.values():
                    continue
                values = {
                    tag: float(row[key]) for key, tag in METRICS.items()
                    if row.get(key) and isfinite(float(row[key]))
                }
                if values:
                    history.setdefault(int(row["epoch"]) + 1, {}).update(values)
    return history


def emit(directory, steps, message=None):
    writer = EventFileWriter(str(directory))
    try:
        stamp = time()
        for step, values in steps:
            summary = Summary(value=[Summary.Value(tag=tag, simple_value=value) for tag, value in values.items()])
            writer.add_event(Event(wall_time=stamp, step=step, summary=summary))
        if message is not None:
            metadata = SummaryMetadata(plugin_data=SummaryMetadata.PluginData(
                plugin_name="text", content=TextPluginData(version=0).SerializeToString(),
            ))
            tensor = TensorProto(dtype="DT_STRING", string_val=[message.encode("utf-8")],
                                 tensor_shape=TensorShapeProto(dim=[TensorShapeProto.Dim(size=1)]))
            summary = Summary(value=[Summary.Value(tag="Trainingsstand", tensor=tensor, metadata=metadata)])
            writer.add_event(Event(wall_time=stamp, step=int(stamp), summary=summary))
    finally:
        writer.close()


class SweepMirror:
    def __init__(self, runs, logdir):
        self.runs = runs
        self.logdir = logdir
        self.plan = json.loads((runs / "plan.json").read_text(encoding="utf-8"))
        self.totals = {name: sum(job["model"] == name for job in self.plan["runs"]) for name in MODELS}
        self.epochs = self.plan["training"]["max_epochs"]
        self.files_seen = {}
        self.last_values = {}
        self.done = set()

    def training_active(self):
        try:
            with FileLock(self.runs / ".training.lock", timeout=0):
                return False
        except Timeout:
            return True

    def mirror_run(self, job):
        key = job["run_directory"]
        folder = self.runs / key
        if key in self.done:
            return self.epochs
        report_path = folder / "run.json"
        report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else None
        if report is None:
            files = sorted(folder.glob("csv/version_*/metrics.csv"),
                           key=lambda path: int(path.parent.name.removeprefix("version_")))
            versions = tuple((path, path.stat().st_mtime_ns) for path in files)
            if self.files_seen.get(key) == versions:
                return self.last_values.get(key, {}).get("progress/epoch", 0)
            history = read_metrics(files)
            self.files_seen[key] = versions
        else:
            history = {
                row["epoch"]: {tag: row[key] for key, tag in METRICS.items()
                               if key in row and isfinite(row[key])}
                for row in report["epochs"]
            }
            history.setdefault(self.epochs, {}).update(
                {f"test/{name}": value for name, value in report["metrics"].items() if name.startswith("accuracy_")}
            )
        latest = 0
        events = []
        seen = self.last_values.setdefault(key, {})
        for epoch, metrics in sorted(history.items()):
            if "loss/validation" in metrics:
                latest = epoch
                metrics["progress/epoch"] = epoch
            unpublished = {tag: value for tag, value in metrics.items() if epoch > seen.get(tag, 0)}
            if unpublished:
                events.append((epoch, unpublished))
                seen.update({tag: epoch for tag in unpublished})
        if events:
            emit(self.logdir / key, events)
        if report is not None:
            self.done.add(key)
        return latest

    def sync(self):
        now = time()
        controller_active = self.training_active()
        active = []
        counts = dict.fromkeys(MODELS, 0)
        for index, job in enumerate(self.plan["runs"], 1):
            epoch = self.mirror_run(job)
            key = job["run_directory"]
            counts[job["model"]] += key in self.done
            checkpoint = self.runs / key / "checkpoints" / "last.ckpt"
            if controller_active and key not in self.done and checkpoint.is_file():
                if now - checkpoint.stat().st_mtime < 45:
                    active.append((index, job, epoch))
        total = len(self.plan["runs"])
        message = [
            f"## {len(self.done)} / {total} Läufe abgeschlossen",
            "",
            f"Aktualisiert am {datetime.now().astimezone():%d.%m.%Y um %H:%M:%S}",
            "",
            "| Modell | Fertig |",
            "| --- | ---: |",
            *(f"| {MODELS[model]} | {count} / {self.totals[model]} |" for model, count in counts.items()),
        ]
        if active:
            message += [
                "", "### Läufe mit neuen Checkpoints", "",
                "| Lauf | Modell | Eingabe | Kopf | Split | Epoche |",
                "| ---: | --- | --- | --- | --- | ---: |",
                *(f"| {index} | {MODELS[job['model']]} | {INPUTS[job['preprocessing']]} | "
                  f"{job['head']} | {job['fold']} | {epoch} / {self.epochs} |" for index, job, epoch in active),
            ]
        elif len(self.done) != total:
            message += ["", "Der Controller ist aktiv." if controller_active else "Der Sweep ist pausiert."]
        emit(self.logdir / "0-Fortschritt",
             [(int(now), {"sweep/completed": len(self.done), "sweep/total": total})], "\n".join(message))


def wait_for_status(url):
    endpoint = url.rstrip("/") + "/data/plugin/text/tags"
    opener = build_opener(ProxyHandler({}))
    deadline = monotonic() + 20
    while monotonic() < deadline:
        try:
            with opener.open(endpoint, timeout=2) as response:
                if "Trainingsstand" in json.load(response).get("0-Fortschritt", ()):
                    return
        except OSError:
            pass
        sleep(0.5)
    raise RuntimeError("TensorBoard konnte den Trainingsstand nicht laden.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs_protocol_v1")
    parser.add_argument("--port", type=int, default=6006)
    parser.add_argument("--open", action="store_true", help="open the status tab in the default browser")
    args = parser.parse_args()
    runs = args.runs.resolve()
    with TemporaryDirectory(dir=runs, prefix=".tensorboard-live-", ignore_cleanup_errors=True) as directory:
        mirror = SweepMirror(runs, Path(directory))
        mirror.sync()
        board = program.TensorBoard()
        board.configure(argv=[None, "--logdir", directory, "--host", "127.0.0.1", "--port", str(args.port),
                              "--reload_interval", "5", "--load_fast", "false"])
        url = board.launch()
        wait_for_status(url)
        status_url = url.rstrip("/") + "/#text"
        print(f"TensorBoard: {status_url}", flush=True)
        if args.open:
            webbrowser.open(status_url)
        try:
            while True:
                sleep(12)
                mirror.sync()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
