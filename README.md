# Digital Pathology WSI Analysis and Domain Bias Study

This repository provides a full pipeline for whole-slide image (WSI) data exploration, patch filtering, multi-model feature extraction, model evaluation, and Lambda GRL adversarial training analysis in digital pathology. Some scripts load pathology foundation models (e.g. CONCH, UNI, Phikon) at runtime; see section 5 for which models are used and where they are loaded from.


## Environment Setup

Python 3.8+ is recommended. Create a virtual environment and install dependencies:

```bash
python -m venv venv
source venv/bin/activate   # Linux/macOS; on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Some scripts depend on external model code and pretrained weights. The following table summarizes which script needs what; details for pathology foundation models are in section 5.

| Script | Dependencies | Notes |
|--------|--------------|-------|
| `wsi_patch_filter.py` | CONCH | `CONCH/` at repo root and `checkpoints/conch/pytorch_model.bin` |
| `multi_model_feature_extractor.py` | UNI, UNI2-H, MUSK, TITAN, CONCH, VIRCHOW, etc. | Corresponding subdirs and `timm`, `transformers`; CONCH path as above |
| `model_evaluation.py` | None | Uses pre-extracted features and CV splits only |
| `lambda_grl_analysis.py` | None | Uses feature dirs and meta CSV only |

CONCH: put the CONCH repo in `CONCH/` and weights in `checkpoints/conch/pytorch_model.bin`. UNI/UNI2-H can be loaded via `timm` from Hugging Face or from local `UNI/` and `./UNI/assets/ckpts/`. MUSK, TITAN, VIRCHOW need their repos at repo root (e.g. `MUSK/`, `TITAN/`, `VIRCHOW/`) and their own installation steps.

### 5. Pathology Foundation Models (Loaded at Runtime)

When you run `wsi_patch_filter.py` or `multi_model_feature_extractor.py`, the code may load one or more pathology foundation models. These are large pretrained models; the first run can trigger downloads from Hugging Face or read from local checkpoints.

Models that may be loaded:

| Model | Script(s) | Source |
|-------|-----------|--------|
| CONCH | `wsi_patch_filter.py`, `multi_model_feature_extractor.py` | Local: `checkpoints/conch/pytorch_model.bin` |
| UNI | `multi_model_feature_extractor.py` | HF Hub or local `./UNI/assets/ckpts/` |
| UNI2-H | `multi_model_feature_extractor.py` | HF Hub or local |
| MUSK | `multi_model_feature_extractor.py` | HF Hub; needs `MUSK/` repo |
| TITAN | `multi_model_feature_extractor.py` | HF Hub; needs `TITAN/` repo |
| ResNet50 | `multi_model_feature_extractor.py` | torchvision (ImageNet) |
| GIGA_PATH | `multi_model_feature_extractor.py` | HF Hub |
| H_OPTIMUS | `multi_model_feature_extractor.py` | HF Hub |
| Phikon | `multi_model_feature_extractor.py` | HF Hub |
| Phikon-V2 | `multi_model_feature_extractor.py` | HF Hub |
| VIRCHOW | `multi_model_feature_extractor.py` | HF Hub; needs `VIRCHOW/` repo |

Full list: CONCH, UNI, UNI2-H, MUSK, TITAN, ResNet50, GIGA_PATH, H_OPTIMUS, Phikon, Phikon-V2, VIRCHOW.

Hugging Face Hub models (need network, sometimes login): UNI/UNI2-H from `MahmoodLab/uni`, `MahmoodLab/UNI2-h`; MUSK from `xiangjx/musk`; TITAN from `MahmoodLab/TITAN`; GIGA_PATH from `prov-gigapath/prov-gigapath`; H_OPTIMUS from `bioptimus/H-optimus-0`; Phikon/Phikon-V2 from `owkin/phikon`, `owkin/phikon-v2`; VIRCHOW from `paige-ai/Virchow`. Local-only: CONCH at `./checkpoints/conch/pytorch_model.bin` (you must obtain the weights yourself).

On first run with a given model, the script may download hundreds of MB to a few GB. Some Hub models are gated and require accepting the license and logging in (`huggingface-cli login`). For offline use, download once with network or use a pre-populated cache. Loading a foundation model usually needs 2–8+ GB GPU RAM; use `--device cpu` if needed.

## Dataset Preparation

You need a directory of `.svs` WSI files, a directory of `.h5` patch-coordinate files (one per WSI), and a label/metadata CSV that includes a column matching WSI filenames (e.g. `filename`) plus whatever columns each script expects (pathology labels, hospital, etc.).

For `data_exploration.py` the CSV must have a `filename` column; the script parses hospital codes from it (e.g. TCGA-style) and can compute distribution stats over other columns. For `wsi_patch_filter.py` you set `label_file` in YAML or via CLI; the CSV must align with WSI filenames and coordinates and contain the label/filter fields used in the config (age, gender, race, hospital, diagnosis, etc.).

Running `wsi_patch_filter.py` writes `results/wsi_patch_filter_<timestamp>/` with `conch_filtered_patches.csv` (filtered patch list) and `cv_splits/` (5-fold splits at WSI level, so no WSI appears in both train and test). Multi-model feature extraction, model evaluation, and Lambda GRL analysis all use this output directory and CSV.

## Running the Scripts

Data exploration — distribution stats and plots over labels and WSI/patch data:

```bash
python data_exploration.py --dataset tcga-brca --label-file /path/to/labels.csv --wsi-dir /path/to/wsi/ --patch-dir /path/to/patch_coords/
```

Output goes under `results/` by dataset name.

WSI patch filter — filter patches with CONCH zero-shot and build 5-fold CV. Either use a YAML config:

```bash
python wsi_patch_filter.py --create-config config.yaml   # then edit paths
python wsi_patch_filter.py --config config.yaml
```

or pass paths on the command line (required: `--wsi-dir`, `--coord-dir`, `--label-file`; optional: `--dataset-name`):

```bash
python wsi_patch_filter.py --dataset-name my_dataset --wsi-dir /path/to/wsi/ --coord-dir /path/to/patch_coords/ --label-file /path/to/labels.csv
```

Verify CV splits — check WSI-level separation (exit 0 if OK):

```bash
python verify_cv_dataset.py --cv-splits results/wsi_patch_filter_<timestamp>/cv_splits
```

Multi-model feature extraction — read patches from WSI, extract features with one or all models, run t-SNE. Requires `conch_filtered_patches.csv` in the input dir. Model choices: `uni`, `uni2-h`, `musk`, `titan`, `resnet50`, `conch`, `giga_path`, `h_optimus`, `phikon`, `phikon-v2`, `virchow`.

```bash
python multi_model_feature_extractor.py --input_dir results/wsi_patch_filter_<timestamp> --wsi_dir /path/to/wsi/ --model conch
# or --all_models to run every available model
```

Model evaluation — train an MLP on pre-extracted features with fixed 5-fold splits for disease and hospital classification:

```bash
python model_evaluation.py --cv_splits_dir results/wsi_patch_filter_<timestamp>/cv_splits --features_dir results/wsi_patch_filter_<timestamp> --original_patches_csv results/wsi_patch_filter_<timestamp>/conch_filtered_patches.csv
```

If you omit `--original_patches_csv`, the script looks for `conch_filtered_patches.csv` inside `features_dir`. You can override `--output_dir`, `--models`, `--num_epochs`, `--learning_rate`, `--batch_size`, `--device`.

Lambda GRL analysis — adversarial training with GRL over the given features/meta, sweeping `lambda_grl`:

```bash
python lambda_grl_analysis.py --meta_path results/wsi_patch_filter_<timestamp>/conch_filtered_patches.csv --base_dir results/wsi_patch_filter_<timestamp> --model_name CONCH
```

Optional: `--cv_splits_dir`, `--original_patches_csv`, `--lambda_range`, and other training/device/output args.

## Recommended Pipeline Order

1. Data exploration (`data_exploration.py`) to confirm labels and paths.
2. Patch filtering and CV (`wsi_patch_filter.py`) to get `conch_filtered_patches.csv` and `cv_splits/`.
3. Verify splits (`verify_cv_dataset.py`).
4. Feature extraction (`multi_model_feature_extractor.py`).
5. Evaluation (`model_evaluation.py`).
6. GRL analysis (`lambda_grl_analysis.py`).

## Directory Structure

```
.
├── data_exploration.py
├── wsi_patch_filter.py
├── verify_cv_dataset.py
├── multi_model_feature_extractor.py
├── model_evaluation.py
├── lambda_grl_analysis.py
├── requirements.txt
├── README.md
├── config.yaml              # optional wsi_patch_filter config
├── CONCH/                   # if using CONCH
├── checkpoints/conch/       # CONCH weights: pytorch_model.bin
└── results/
    └── wsi_patch_filter_<ts>/
        ├── conch_filtered_patches.csv
        ├── cv_splits/
        └── <model>_features/
```

## FAQ

CONCH not found: ensure `CONCH/` is at repo root and `checkpoints/conch/pytorch_model.bin` exists, or install CONCH per its docs and fix paths.

OpenSlide errors: install the system library (e.g. `apt-get install openslide-tools` or `brew install openslide`), then `pip install openslide-python`.

CUDA/GPU: scripts default to `--device auto` and will use GPU when available. For full options, run any script with `--help`.
