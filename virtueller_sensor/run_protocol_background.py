"""Keep the approved sweep running from a local Windows session."""

import ctypes
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
from time import sleep
import traceback
from urllib.request import build_opener, ProxyHandler
import webbrowser

from filelock import FileLock, Timeout


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "runs_protocol_v1"
TENSORBOARD_PORT = 6006
MAX_RETRIES_WITHOUT_PROGRESS = 5
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def progress(run_folders):
    completed = sum((folder / "run.json").is_file() for folder in run_folders)
    latest = 0
    for folder in run_folders:
        try:
            latest = max(latest, (folder / "checkpoints" / "last.ckpt").stat().st_mtime_ns)
        except FileNotFoundError:
            continue
    return completed, latest


def open_dashboard(console, log):
    from live_tensorboard import wait_for_status

    url = f"http://127.0.0.1:{TENSORBOARD_PORT}"
    opener = build_opener(ProxyHandler({}))
    try:
        with opener.open(url + "/data/plugin/text/tags", timeout=1) as response:
            ready = "Trainingsstand" in json.load(response).get("0-Fortschritt", ())
    except (OSError, ValueError):
        ready = False
    server = None
    if not ready:
        python = Path(sys.executable).with_name("python.exe")
        command = [str(python), "-u", str(ROOT / "virtueller_sensor" / "live_tensorboard.py"),
                   "--runs", str(OUTPUT), "--port", str(TENSORBOARD_PORT)]
        with (console / "background-tensorboard.log").open("ab", buffering=0) as stream:
            server = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream,
                                      stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        wait_for_status(url)
    except Exception:
        if server is not None and server.poll() is None:
            server.terminate()
            server.wait()
        raise
    status_url = url + "/#text"
    if not webbrowser.open(status_url):
        raise RuntimeError(f"TensorBoard is ready at {status_url}, but the default browser did not open.")
    print(f"TensorBoard ready at {status_url}; default browser opened.", file=log, flush=True)


def supervise(log, controller_log):
    def note(message):
        print(f"{datetime.now().astimezone().isoformat(timespec='seconds')}  {message}", file=log, flush=True)

    plan = json.loads((OUTPUT / "plan.json").read_text(encoding="utf-8"))
    run_folders = [OUTPUT / job["run_directory"] for job in plan["runs"]]
    python = Path(sys.executable).with_name("python.exe")
    command = [str(python), "-u", str(ROOT / "virtueller_sensor" / "run_protocol_parallel.py"),
               "--output", str(OUTPUT), "--workers", "2"]
    training = FileLock(OUTPUT / ".training.lock")
    set_execution_state = ctypes.windll.kernel32.SetThreadExecutionState
    set_execution_state.argtypes = [ctypes.c_uint32]
    set_execution_state.restype = ctypes.c_uint32
    kept_awake = bool(set_execution_state(ES_CONTINUOUS | ES_SYSTEM_REQUIRED))
    failures = 0
    note(f"Supervisor started. Idle-sleep inhibition {'active' if kept_awake else 'unavailable'}.")
    try:
        while True:
            note("Waiting for the training lock before checking the saved sweep.")
            with training.acquire(poll_interval=5):
                before = progress(run_folders)
            if before[0] == len(run_folders):
                note(f"Sweep completed ({before[0]}/{len(run_folders)}).")
                return 0
            note(f"Starting the parallel runner from the saved state ({before[0]}/{len(run_folders)} completed).")
            with controller_log.open("ab", buffering=0) as stream:
                stamp = datetime.now().astimezone().isoformat(timespec="seconds")
                stream.write(f"\n--- Controller start {stamp} ---\n".encode())
                result = subprocess.run(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream,
                                        stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
                stream.write(f"\n--- Controller exit {result.returncode} ---\n".encode())
            after = progress(run_folders)
            if after[0] == len(run_folders):
                note(f"Sweep completed ({after[0]}/{len(run_folders)}).")
                return 0
            failures = 0 if after != before else failures + 1
            if failures >= MAX_RETRIES_WITHOUT_PROGRESS:
                note(f"Stopped after {failures} attempts without a new checkpoint. See {controller_log.name}.")
                return result.returncode or 1
            delay = 30 if failures == 0 else 60 * failures
            note(f"Controller exited with code {result.returncode}. Resuming in {delay} seconds.")
            sleep(delay)
    finally:
        if kept_awake:
            set_execution_state(ES_CONTINUOUS)


def main():
    console = OUTPUT / "console"
    console.mkdir(exist_ok=True)
    with (console / "background-supervisor.log").open("a", encoding="utf-8", buffering=1) as log:
        try:
            open_dashboard(console, log)
            with FileLock(OUTPUT / ".background-supervisor.lock", timeout=0):
                return supervise(log, console / "background-controller.log")
        except Timeout:
            return 0
        except Exception:
            traceback.print_exc(file=log)
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
