# BAND

Bidimensional Empirical Mode Decomposition-based Noise Aware Progressive Denoise Network for Unknown Industrial CT Image

Code is intended solely for academic purposes and should not be used for commercial deployment.

---

## Repository Structure

```text
BAND/
├── train.py              # Training entry point for both stages
├── test.py               # Inference entry point for a trained checkpoint
├── band/                 # Model, training, and inference implementation
├── tests/                # Unit tests
├── config.yaml           # Default training configuration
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
| Shell | Bash on Linux or PowerShell on Windows |
| Python | 3.11 for the environment shown here |
| PyTorch | 2.9.0 with the CUDA 12.8 wheel for GPU use, or the CPU wheel |
| Python dependencies | Pinned in [requirements.txt](requirements.txt) |

## Installation

Run the commands from the repository root. On Linux, create and activate a Python environment with the following commands.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

In Windows PowerShell, use the following commands.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the dependencies and check both command-line entry points.

```bash
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install .
python train.py --help
python test.py --help
```

For CPU-only installation, use the PyTorch index `https://download.pytorch.org/whl/cpu`.

---

## Run and Reproduce

Edit the root `config.yaml` before running either script. The paths shown below are examples. You can use absolute paths or paths relative to the YAML file. Use a new or empty output directory outside the input directory.

```yaml
device: cuda
paths:
  train:
    input: data/volume
    output: runs/train
    init_model: null
  test:
    input: data/test_volume
    output: runs/test
    model: runs/train/stage2_3d/models/BAND.pth
```

Set `paths.train.init_model` to a compatible `BAND_2d.pth` to initialize training from its weights. A value of `null` starts a fresh model. For CPU runs, set `device: cpu`.

### Train

```bash
python train.py
```

The training script runs both stages. Edit these settings in `config.yaml` to change the training parameters.

| YAML settings | What they control |
| --- | --- |
| `train.iterations`, `train3d.iterations` | Training steps for stages 1 and 2 |
| `train.learning_rate`, `train3d.learning_rate` | Learning rates for stages 1 and 2 |
| `data.batch_size`, `volume.batch_size` | Training batch sizes for stages 1 and 2 |
| `train.noise_scale`, `train.correction_strength` | Noise scale and reconstruction correction strength |

For a full two-stage run, keep `data.context_slices: 1`, `volume.z_kernel: 3`, and `volume.z_halo: 1`. When `native_warmup` is enabled, use `train.native_teacher_step: auto` to follow the configured warm-up length.

### Test with a Checkpoint

```bash
python test.py
```

Set `paths.test.input` to the volume you want to process and `paths.test.model` to the final `BAND.pth` checkpoint. The test script runs inference and saves the denoised slices. It keeps the model settings and correction values saved in the selected checkpoint.

### Select a Different YAML File

```bash
python train.py --config config.custom.yaml
python test.py --config config.custom.yaml
```

Existing command-line flags are available as one-run overrides. Run `python train.py --help` or `python test.py --help` to list them. The installed `band train` and `band predict` commands accept the same configuration.

### Expected Outputs

| Location | Contents |
| --- | --- |
| `runs/train/stage1_2d/models/BAND_2d.pth` | 2D checkpoint that can initialize a later training run |
| `runs/train/stage2_3d/models/BAND.pth` | Checkpoint used by the inference command |
| `runs/train/stage1_2d/` and `runs/train/stage2_3d/` | Training logs, `config.resolved.yaml`, `dataset_manifest.json`, and `environment.json` |
| `runs/test/` | One denoised image per input slice, with matching filenames |
| `runs/test/runtime_profile.json` | Inference timing and model complexity |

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
| `python` cannot open `train.py` or `test.py` | Open a terminal in the repository root. |
| CUDA is unavailable | Check that PyTorch detects your GPU, or set `device: cpu` in the YAML file. |
| The configuration file cannot be opened | Check the path passed with `--config` or restore the root `config.yaml`. |
| The output directory is already populated | Use a fresh output path for the new run. |
| Test input contains multiple volumes | Set `paths.test.input` to a directory containing the slices of one volume. |
| Inference rejects the checkpoint | Set `paths.test.model` to the `stage2_3d/models/BAND.pth` file from the training run. |
| Training rejects the initialization checkpoint | Use a `stage1_2d/models/BAND_2d.pth` file that matches the model settings in your training configuration. |
