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
| [`preprocessing_figure.py`](virtueller_sensor/preprocessing_figure.py) | How one recording becomes the five-channel STFT input |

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

The [preprocessing figure](reports/KES27_Preprocessing.pdf) follows one LK000 recording from the recorder file to the normalized model input. `preprocessing_figure.py` draws it from `Test_LK_000.zip` and the cache. Add `--formats pdf svg png` for editable and raster versions.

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

## Model references

The three model families are small adaptations of the following architectures. They are trained from scratch, without pretrained weights.

| Model | Source | Use in this repository |
|---|---|---|
| Temporal | Vaswani et al., 2017 | Transformer encoder with one token per time step |
| ViT | Dosovitskiy et al., 2021 | Square spectrogram patches and a class token |
| FFTP | Makineni et al., 2025 | Patches that span all frequencies and four consecutive time steps |

```bibtex
@inproceedings{vaswani2017attention,
  title     = {Attention Is All You Need},
  author    = {Vaswani, Ashish and Shazeer, Noam and Parmar, Niki and Uszkoreit, Jakob and Jones, Llion and Gomez, Aidan N. and Kaiser, {\L}ukasz and Polosukhin, Illia},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {30},
  year      = {2017},
  url       = {https://arxiv.org/abs/1706.03762}
}

@inproceedings{dosovitskiy2021image,
  title     = {An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale},
  author    = {Dosovitskiy, Alexey and Beyer, Lucas and Kolesnikov, Alexander and Weissenborn, Dirk and Zhai, Xiaohua and Unterthiner, Thomas and Dehghani, Mostafa and Minderer, Matthias and Heigold, Georg and Gelly, Sylvain and Uszkoreit, Jakob and Houlsby, Neil},
  booktitle = {International Conference on Learning Representations},
  year      = {2021},
  url       = {https://arxiv.org/abs/2010.11929}
}

@misc{makineni2025fftp,
  title         = {Full-Frequency Temporal Patching and Structured Masking for Enhanced Audio Classification},
  author        = {Makineni, Aditya and Geng, Baocheng and Tian, Qing},
  year          = {2025},
  eprint        = {2508.21243},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SD},
  url           = {https://arxiv.org/abs/2508.21243}
}
```
