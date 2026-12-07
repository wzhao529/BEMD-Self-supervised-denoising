# BAND

Bidimensional Empirical Mode Decomposition-based Noise Aware Progressive Denoise Network for Unknown Industrial CT Image

Code is intended solely for academic purposes and should not be used for commercial deployment. All copyrights are protected by patents.

---

## Repository Structure

```text
BAND/
├── band/                 # Python package and command-line entry point
├── tests/                # Included tests
├── config.yaml           # Training configuration used in this guide
├── requirements.txt     # Pinned Python dependencies
├── pyproject.toml        # Package installation settings
├── README.md             # Reproduction guide
└── LICENSE               # MIT license
```

## Sample Data

Use one noisy CT volume. The repository contains the code, and the example requires you to supply the input images.

```text
data/volume/
├── 0000.png
├── 0001.png
├── 0002.png
└── ...
```

## Environment Requirements

| Item | Requirement |
| --- | --- |
| Shell | Bash on Linux for the commands below |
| Python | 3.11 for the environment shown here |
| PyTorch | 2.9.0 with the CUDA 12.8 wheel for GPU use, or the CPU wheel |
| Python dependencies | Pinned in [requirements.txt](requirements.txt) |

## Installation

Run the commands from the repository root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install .
band --help
```

For CPU-only installation, use the PyTorch index `https://download.pytorch.org/whl/cpu`.

---

## Run and Reproduce

Run training and inference from the repository root. Use the same input stack for both commands to reproduce this example. Each output directory must be new or empty and must be separate from the input directory.

### Train

```bash
band train --config config.yaml --input data/volume --output runs/train
```

### Run Inference

```bash
band predict --input data/volume --model runs/train/stage2_3d/models/BAND.pth --output runs/denoised
```

### Command Options

| Option | Command | Purpose |
| --- | --- | --- |
| `--input <directory>` | `train`, `predict` | Directory containing the ordered input slices |
| `--output <directory>` | `train`, `predict` | New or empty directory for the run |
| `--config <file>` | `train` | Training configuration. Pass the root-level `config.yaml` explicitly for this checkout. |
| `--model <file>` | `predict` | Path to the `BAND.pth` checkpoint produced by training |
| `--device {cuda,cpu}` | `train`, `predict` | CUDA is the default. Add `--device cpu` to both commands for CPU runs. |

### Expected Outputs

| Location | Contents |
| --- | --- |
| `runs/train/stage2_3d/models/BAND.pth` | Checkpoint used by the inference command |
| `runs/train/stage1_2d/` and `runs/train/stage2_3d/` | Training logs, `config.resolved.yaml`, `dataset_manifest.json`, and `environment.json` |
| `runs/denoised/` | One denoised image per input slice, with matching filenames |
| `runs/denoised/runtime_profile.json` | Inference timing and model complexity |

### Run the Included Tests

```bash
python -m unittest discover -s tests -v
```

---

## Input Data Format

| Item | Requirement |
| --- | --- |
| Layout | One grayscale image per slice, with all slices of a volume in the same directory |
| File types | PNG recommended. TIFF, BMP, and JPEG also accepted. |
| Dimensions | Same height and width for all slices |
| Slice order | Numeric filenames that follow the axial order, such as `0000.png`, `0001.png`, and `0002.png` |
| Training input | At least two adjacent slices. Use the full stack for this example. |

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| `band: command not found` | Activate `.venv` and run `python -m pip install .` from the repository root. |
| `CUDA is unavailable` | Check that PyTorch detects your GPU, or append `--device cpu` to training and inference. |
| `config.yaml` cannot be opened | Run from the repository root and pass `--config config.yaml`. |
| `Choose a new or empty output directory` | Use a fresh output path for the new run. |
| `Pass one continuous volume per invocation` | Point `--input` to a directory containing the slices of one volume. |
| Inference rejects the checkpoint | Set `--model` to the `stage2_3d/models/BAND.pth` file from the training run. |
