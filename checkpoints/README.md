# BinParam Checkpoint Reproduction Notes

This directory contains the binary best model used for the PyMAF-based BinParam 3DPW evaluation.

## Files

- `model_best.pth`
  - Pure `state_dict` exported from `model_best.pt`.
  - Contains only model tensors and can be loaded with `model.load_state_dict(...)`.


## Required Config

Use:

```text
configs/binparam_pymaf_res50_mix_best.yaml
```

Important values:

```yaml
MODEL:
  PyMAF:
    BACKBONE: res50
    MAF_ON: false
    N_ITER: 3
    AUX_SUPV_ON: true
    MLP_DIM: [256, 128, 64, 5]
POSE_RES_MODEL:
  PRETR_SET: imagenet
  PRETRAINED_IM: /data/cyj/code/PyMAF/logs/bi_encoder_weights_RBONN.pth
LOSS:
  DISTILLATION:
    ENABLED: true
    ALPHA: 0.01
    TYPE: kl
```

Dataset paths are resolved from `core/path_config.py`. For 3DPW evaluation, the code uses:

```text
DATASET_FILES[0]['3dpw'] = /data/cyj/code/PyMAFX/data/dataset_extras/3dpw_test.npz
DATASET_FOLDERS['3dpw'] = /data/cyj/code/PyMAFX/data/dataset/human/3DPW
```

## Required `models/pymaf_net.py` Switches

The checkpoint is tied to the current `models/pymaf_net.py` architecture switches. Do not change these when reproducing the reported result:

```python
iter_number = 1
UPSAMPLE_METHOD = 'transpose'
FEATURE_ENCODER_GRADIENT = True
BINARY_DECONV = False
ENCODER_BINARIZE = True
DECODER_BINARIZE_LAYER = "test"
TEST_NUM = 63
DECODER_BINARIZE_LAYER_DEPTH = 2
KEEP_LAST_LAYER_FULL_PRECISION = False
```

`models/bi_pose_resnet.py` must also keep:

```python
RBONN = True
```

With `DECODER_BINARIZE_LAYER == "test"` and `TEST_NUM == 63`, the regressor uses:

- `SoftHistogramEntropy1D(n_bins=64, vmin=-4.0, vmax=4.0, sigma=0.25, standardize=True)`
- `lambda_ent_xc = 0.01`
- binary `fc1` and `fc2` implemented by `BiLinear`
- learnable fusion coefficients `lamda1` and `lamda2`, initialized to `1.0` and `0.1`
- a normalized `1024 x 1024` Hadamard matrix for ORC fusion:

```python
xc = lamda1 * (xc1 @ hadamard) + lamda2 * xc2
```

The encoder is binarized through `models/bi_pose_resnet.py` and loads:

```text
/data/cyj/code/PyMAF/logs/bi_encoder_weights_RBONN.pth
```

## Evaluation Commands

Dry run, only checking model/config/checkpoint/dataset loading:

```bash
/data/cyj/conda/miniconda/envs/pymafx/bin/python eval.py --dry_run --skip_layer_stats
```

Dry run with the pure `.pth` state dict:

```bash
/data/cyj/conda/miniconda/envs/pymafx/bin/python eval.py \
  --checkpoint checkpoints/model_best.pth \
  --dry_run \
  --skip_layer_stats
```

One-batch smoke test:

```bash
/data/cyj/conda/miniconda/envs/pymafx/bin/python eval.py \
  --batch_size 1 \
  --num_workers 0 \
  --max_batches 1 \
  --skip_layer_stats \
  --log_freq 1
```

Full 3DPW reproduction:

```bash
scripts/eval_binparam_3dpw.sh
```

Equivalent explicit command:

```bash
/data/cyj/conda/miniconda/envs/pymafx/bin/python eval.py \
  --checkpoint checkpoints/model_best.pt \
  --cfg_file configs/binparam_pymaf_res50_mix_best.yaml \
  --dataset 3dpw \
  --batch_size 32 \
  --num_workers 8 \
  --skip_layer_stats \
  --expected_pve 127.4 \
  --expected_mpjpe 108.9 \
  --expected_recon_error 65.0 \
  --tolerance_mm 1.0
```

## Expected Paper Metrics

This checkpoint corresponds to **BinParam(RBONN)** in the paper.

| Dataset | MPVPE/PVE | MPJPE | PA-MPJPE |
| --- | ---: | ---: | ---: |
| 3DPW | 127.4 mm | 108.9 mm | 65.0 mm |

`eval.py` prints PA-MPJPE as `Reconstruction Error`.

