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

## Set up the environment

From the repository root on Windows, using Python 3.12 and an NVIDIA GPU:

```powershell
py -3.12 -m venv .venv-cuda
.\.venv-cuda\Scripts\python.exe -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
.\.venv-cuda\Scripts\python.exe -m pip install -r virtueller_sensor/requirements.txt
```

Provide the original V1 PNGs in `spectrogram/` and the prepared five-channel dataset in `prepared/`. The preprocessing script can build the five-channel dataset from the four `Test_LK_*.zip` recorder archives.

```powershell
.\.venv-cuda\Scripts\python.exe virtueller_sensor/preprocessing.py --data-dir . --output prepared
```

The audited run uses the existing five-channel cache. Preserve that cache and the original PNGs to reproduce the exact inputs of a saved run. Protocol v1 verifies data and source fingerprints when resuming.

## Run and monitor the sweep

```powershell
.\.venv-cuda\Scripts\python.exe virtueller_sensor/run_experiments.py --protocol-v1 --seeds 11 --plan-only
.\.venv-cuda\Scripts\python.exe -u virtueller_sensor/run_experiments.py --protocol-v1 --seeds 11 --execute
```

The second command starts or resumes the default sweep in `runs_protocol_v1/`. The default order is Temporal, ViT and then FFTP. After the run directory and plan are initialized, `run_protocol_parallel.py --workers 2` can resume with two workers on the same GPU. Run one controller at a time.

- `KES27_Hintergrundstart.cmd` opens TensorBoard and resumes the initialized sweep in the local Windows session.
- `KES27_TensorBoard.cmd` opens TensorBoard at [localhost:6006](http://127.0.0.1:6006/#text).
- `runs_protocol_v1/summary.csv` tracks completed runs. The per-run folders contain predictions, curves and checkpoints.

## Results

The [PDF](reports/KES27_Protocol_v1_Results.pdf) and [CSV](reports/summary.csv) are a versioned snapshot of protocol v1. The [protocol settings](reports/protocol.json) record the six splits and training configuration used for that snapshot.

```powershell
.\.venv-cuda\Scripts\python.exe virtueller_sensor/draw_protocol_results.py
```

The report verifies test metrics against the recording-level predictions and covers the complete 72-run plan. Measurement archives, generated inputs, checkpoints and local logs are kept in the experiment workspace.
