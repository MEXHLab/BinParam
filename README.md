# BinParam PyMAF Codebase

This repository has been trimmed around the Neurocomputing 2025 submission:

**BinParam: Binarized Human Parametric Modeling via Distribution Alignment and Orthogonal Residuals**

The retained code focuses on the human parametric regression experiments based on PyMAF:

- training: `train.py`, `core/`, `datasets/base_dataset.py`, `datasets/mixed_dataset.py`
- evaluation: `eval.py`
- model definitions: `models/pymaf_net.py`, `models/teacher_pymaf_net.py`, binary layers in `models/bi_pose_resnet.py`, `models/biconv.py`, `models/bimlp.py`
- SMPL and geometry utilities: `models/smpl.py`, `utils/geometry.py`, `utils/pose_utils.py`
- distillation and profiling utilities: `utils/distillation_loss.py`, `utils/model_analysis.py`, `profile_model.py`
- configs: `configs/pymaf_config.yaml`, `configs/hmr_config.yaml`, `configs/distillation_example.yaml`

Code that is useful for old demos, external evaluation packages, single-use scripts, cache files, or non-paper experiments has been moved to `archive_not_for_paper/`.

## Paper-Relevant Components

- **Binary encoder / binary convolution backbone**: `models/bi_pose_resnet.py`
- **BinParam main regressor, EDA, entropy regularization, ORC/Hadamard paths**: `models/pymaf_net.py`
- **Teacher model for distillation**: `models/teacher_pymaf_net.py`
- **Distillation loss wrapper**: `utils/distillation_loss.py`
- **Model complexity reporting**: `profile_model.py`, `utils/model_analysis.py`

## Common Commands

Train:

```bash
python3 train.py --regressor pymaf_net --cfg_file configs/pymaf_config.yaml
```

Evaluate:

```bash
python3 eval.py --checkpoint path/to/model_best.pt --dataset 3dpw --cfg_file configs/pymaf_config.yaml
```

Profile:

```bash
python3 profile_model.py --cfg_file configs/pymaf_config.yaml --input_size 224
```

## Archive

See `archive_not_for_paper/MANIFEST.md` for the rationale and restore notes for moved files.
