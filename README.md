# BinParam PyMAF Codebase

This repository has been trimmed around the Neurocomputing 2025 submission:

**BinParam: Binarized Human Parametric Modeling via Distribution Alignment and Orthogonal Residuals**

The retained code focuses on the human parametric regression experiments based on PyMAF:

- training: `train.py`, `core/`, `datasets/base_dataset.py`, `datasets/mixed_dataset.py`
- evaluation: `eval.py`
- model definitions: `models/pymaf_net.py`, `models/teacher_pymaf_net.py`, binary layers in `models/bi_pose_resnet.py`, `models/biconv.py`, `models/bimlp.py`
- SMPL and geometry utilities: `models/smpl.py`, `utils/geometry.py`, `utils/pose_utils.py`
- distillation and profiling utilities: `utils/distillation_loss.py`, `utils/model_analysis.py`, `profile_model.py`
- configs: `configs/binparam_pymaf_res50_mix_best.yaml`, `configs/pymaf_config.yaml`, `configs/hmr_config.yaml`, `configs/distillation_example.yaml`

Code that is useful for old demos, external evaluation packages, single-use scripts, cache files, or non-paper experiments has been moved to `archive_not_for_paper/`.

## Paper-Relevant Components

- **Binary encoder / binary convolution backbone**: `models/bi_pose_resnet.py`
- **BinParam main regressor, EDA, entropy regularization, ORC/Hadamard paths**: `models/pymaf_net.py`
- **Teacher model for distillation**: `models/teacher_pymaf_net.py`
- **Distillation loss wrapper**: `utils/distillation_loss.py`
- **Model complexity reporting**: `profile_model.py`, `utils/model_analysis.py`

## Released Best Model

The paper best checkpoint is stored in `checkpoints/`:

- training checkpoint: `checkpoints/model_best.pt`
- pure state dict: `checkpoints/model_best.pth`
- training config: `configs/binparam_pymaf_res50_mix_best.yaml`
- source experiment: `logs/pymaf_res50_mix/pymaf_res50_mix_as_lp3_mlp256-128-64-5_Oct21-14-55-49-Xfv/checkpoints/model_best.pt`

This checkpoint corresponds to **BinParam(RBONN)** in Table 1 of the paper. The expected 3DPW metrics are:

| Dataset | MPVPE/PVE ↓ | MPJPE ↓ | PA-MPJPE ↓ |
| --- | ---: | ---: | ---: |
| 3DPW | 127.4 mm | 108.9 mm | 65.0 mm |

## Common Commands

Train:

```bash
python3 train.py --regressor pymaf_net --cfg_file configs/pymaf_config.yaml
```

Evaluate:

```bash
python3 eval.py
```

The default evaluation uses the released best model on 3DPW. For the exact paper check:

```bash
scripts/eval_binparam_3dpw.sh
```

Equivalent explicit command:

```bash
python3 eval.py \
  --checkpoint checkpoints/model_best.pt \
  --cfg_file configs/binparam_pymaf_res50_mix_best.yaml \
  --dataset 3dpw \
  --skip_layer_stats \
  --expected_pve 127.4 \
  --expected_mpjpe 108.9 \
  --expected_recon_error 65.0
```

Profile:

```bash
python3 profile_model.py \
  --checkpoint checkpoints/model_best.pt \
  --cfg_file configs/binparam_pymaf_res50_mix_best.yaml \
  --input_size 224
```

See `checkpoints/README.md` for the exact checkpoint format, model switches in `models/pymaf_net.py`, and reproducible evaluation commands.

## Git LFS

The released checkpoint is 290 MB, so it is tracked through Git LFS via `.gitattributes`. Before pushing or pulling the checkpoint, make sure Git LFS is available:

```bash
git lfs install
git lfs pull
```

## Archive

See `archive_not_for_paper/MANIFEST.md` for the rationale and restore notes for moved files.
