# KES 27 | Virtual speed and torque sensor

The KES 27 experiments classify speed and torque from vibration spectrograms across four equipment age levels. Protocol v1 evaluates 72 combinations of Transformer architecture, input, prediction head and age split.

| Factor | Protocol v1 |
|---|---|
| Models | Temporal Transformer, ViT and FFTP |
| Inputs | Original V1 PNG spectrograms and five vibration channels as log-power STFT tensors |
| Prediction heads | Joint load-point classifier, or separate speed and torque classifiers |
| Age splits | LK000 → LK750, LK250 → LK500 and four leave-one-age-out folds |
| Labels | 77 matched nominal load points per age. The separate heads use 8 speed and 11 torque classes. |
| Training | Seed 11, 250 fixed epochs, batch size 64, Chicks4FreeID Muon + AdamW, cosine learning rate with 37.5-epoch warmup and peak 0.001 |
| Checkpoint | Lowest validation loss over the full training run |

Load-point accuracy is the fraction of test recordings with **both** speed and torque classified correctly. The input comparison includes differences in spectrogram preparation and the number of vibration channels.

## Code

| File | Contents |
|---|---|
| [`protocol.py`](virtueller_sensor/protocol.py) | Every protocol setting, the six age splits and the run plan |
| [`preprocess.py`](virtueller_sensor/preprocess.py) | Load points and the recorder archive → five-channel STFT cache conversion |
| [`data.py`](virtueller_sensor/data.py) | PNG decoding, the STFT cache, normalization, label encoding and accuracy |
| [`model.py`](virtueller_sensor/model.py) | The three Transformer tokenizations and the per-channel temporal fusion |
| [`muon.py`](virtueller_sensor/muon.py) | Muon for the encoder weight matrices, AdamW for all other parameters |
| [`training.py`](virtueller_sensor/training.py) | Augmentation, the Lightning module and one complete run |
| [`train.py`](virtueller_sensor/train.py) | Command line entry point for the sweep |
| [`report.py`](virtueller_sensor/report.py) | Results PDF, summary CSV and protocol settings |

## Set up the environment

From the repository root on Windows, using Python 3.12 and an NVIDIA GPU:

```powershell
py -3.12 -m venv .venv-cuda
.\.venv-cuda\Scripts\python.exe -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
.\.venv-cuda\Scripts\python.exe -m pip install -r virtueller_sensor/requirements.txt
```

## Provide the data

- `spectrogram/` holds the original V1 PNGs, 30 images of 128 × 128 pixels per recording. The models use the central 20 images.
- `prepared/` holds the five-channel STFT cache. Build it from the four `Test_LK_*.zip` recorder archives:

```powershell
.\.venv-cuda\Scripts\python.exe virtueller_sensor/preprocess.py --data-dir . --output prepared
```

The published runs read an earlier cache that stores the same values with channel and frequency combined in one axis. [`data.py`](virtueller_sensor/data.py) reads both layouts.

## Run the sweep

```powershell
.\.venv-cuda\Scripts\python.exe virtueller_sensor/train.py --plan-only
.\.venv-cuda\Scripts\python.exe -u virtueller_sensor/train.py
```

The first command prints the plan. The second trains the 72 runs into `runs_protocol_v1/`, in the order Temporal, ViT, FFTP. It skips completed runs and resumes interrupted ones from their last checkpoint. To use two processes on the same GPU, start one with `--shard 1/2` and one with `--shard 2/2`.

On Windows, `KES27_Hintergrundstart.cmd` starts both shards as hidden background processes and logs to `runs_protocol_v1/console/`. Start it again to resume after an interruption. `KES27_Bericht.cmd` regenerates the report and opens the PDF.

Every run is deterministic for a given GPU and software stack. `plan.json` records the input and source file hashes, and `runtime.json` records the GPU. Each run folder contains the Lightning CSV log, the best and last checkpoints, `model.pt`, `predictions.csv` and `run.json`.

## Results

```powershell
.\.venv-cuda\Scripts\python.exe virtueller_sensor/report.py
```

The command writes the [PDF](reports/KES27_Protocol_v1_Results.pdf), [CSV](reports/summary.csv) and [protocol settings](reports/protocol.json) to `reports/`. It recomputes every accuracy from the saved recording-level predictions and works on a partially completed sweep.

The tag `protocol-v1-results` holds the exact source that produced the published runs. Its file hashes match `code_sha256` in their `plan.json`. The current code is a cleanup of that source. It produces the same plan and the same initial weights, data, augmentation, optimizer updates and learning-rate schedule.
