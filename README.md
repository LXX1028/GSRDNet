# GSRD-Net

This release provides the GSRD-Net training and testing workflow for infrared–visible remote-sensing registration and pretrained weights for infrared–visible and optical–SAR registration. In the infrared–visible workflow, the predicted affine transform maps moving visible image pixels to fixed infrared image pixels.

## Pretrained weights

Both checkpoints contain the exact trained model parameters from epoch 200. These files are for inference and evaluation. To resume training with optimizer and scheduler state, use a full checkpoint created by `train.py`.

| Checkpoint | Training data | Fixed image | Moving image |
| --- | --- | --- | --- |
| `checkpoint/gsrdnet_ir_visible.pth` | MRSR infrared–visible | Grayscale infrared | RGB visible |
| `checkpoint/gsrdnet_optical_sar.pth` | MRSR optical–SAR | Grayscale SAR | RGB optical |

The training and fixed Test400 commands below use the infrared–visible dataset. For optical–SAR inference, use `evaluate.load_model` with `configs/gsrd_net.yaml` and `checkpoint/gsrdnet_optical_sar.pth`. Pass the model, a fixed grayscale SAR tensor, a moving RGB optical tensor, and a zero-based pair index to `evaluate.register` under `torch.inference_mode()`. The input shapes are `[1, 1, 256, 256]` and `[1, 3, 256, 256]`, respectively. Use float32 intensities in [0, 1] on the model's device. The returned `H_pred` maps moving optical coordinates to fixed SAR coordinates.


## 1. Install the dependencies

The reference environment is Python 3.8.20, PyTorch 2.0.0 with CUDA 11.8, and an NVIDIA RTX A4000. From the GSRDNet directory, run:

```bash
conda create -n gsrdnet python=3.8 -y
conda activate gsrdnet
python -m pip install -r requirements.txt
```

The pinned PyTorch build uses CUDA 11.8. The GPU requires a compatible NVIDIA driver. Both scripts also accept `--device cpu`. See the [PyTorch version archive](https://pytorch.org/get-started/previous-versions/#v200) for platform-specific builds.

## 2. Prepare the training and validation data

Start from pre-aligned infrared and visible pairs. Put the infrared images in `irr` and the visible images in `rgb`, using the same filename stem for each pair. Keep the training and validation pairs in separate directories. The loader converts infrared images to grayscale and visible images to RGB, resizes them to 256 × 256, and scales intensities to [0, 1].

```text
data/paired/
├── train/
│   ├── irr/
│   └── rgb/
└── val/
    ├── irr/
    └── rgb/
```

The paper configuration uses 3,200 training pairs and 400 validation pairs from the [MRSR dataset](https://github.com/Ahuer-Lei/MMRNet#mrsr-dataset) infrared–visible subset. During training the script applies a known random geometric perturbation to the visible image, so the files under `train/rgb` and `val/rgb` should contain the original aligned images.

## 3. Train

```bash
python train.py --config configs/gsrd_net.yaml --data_root data/paired --device cuda
```

`configs/gsrd_net.yaml` specifies 200 epochs, batch size 8, and seed 42. Use `--data_root` for a dataset stored elsewhere. Enclose a path in quotes if it contains spaces.

- `outputs/baseline/metrics.csv` contains the training and validation logs.
- `outputs/baseline/checkpoints/latest.pth` contains the final checkpoint for the run.
- A full run also exports the final checkpoint to `checkpoint/latest.pth` and the validation-best checkpoint to `checkpoint/best.pth`. The paper uses the final checkpoint.

For a new full run, use a fresh `training.output_dir`, `training.latest_weight`, and `training.best_weight` in the YAML file. Use `--num_workers 0` if worker startup is unavailable in your environment.

## 4. Prepare the fixed test set

The paper evaluation uses the original ordered 400-pair infrared–visible manifest. Each row points to the fixed infrared image, the already perturbed moving visible image, and the ground-truth transformations. Test image files should be 256 × 256. Keep the original order to reproduce the per-pair RANSAC seeds. To reproduce the paper results, obtain the paper test manifest and images separately and use the bundled infrared–visible checkpoint. You can also evaluate your own checkpoint on a fixed 400-pair set prepared in the same format.

Use a UTF-8 CSV with the following required fields. The example shows one row of the 400-row file.

```csv
sample_id,irr_path,rgb_warped_path,transform_npz_path,h_gt_direction
000001,images/irr/000001.png,images/rgb_warped/000001.png,transforms/000001.npz,moving_warped_to_fixed_ir
```

Image and transform paths can be absolute or relative to the CSV directory. If you relocate an existing manifest, update the three path columns while preserving sample IDs and row order. Optional `sha256_irr`, `sha256_rgb_warped`, and `sha256_transform` columns are checked when present.

Each `.npz` file contains two inverse 3 × 3 matrices in pixel coordinates:

| Array | Direction |
| --- | --- |
| `H_original_to_warped` | Fixed infrared coordinates to perturbed moving visible coordinates |
| `H_warped_to_original` | Perturbed moving visible coordinates to fixed infrared coordinates |

Ground truth is used to calculate evaluation metrics. The model, descriptor matching, and RANSAC estimate the transform from the two input images.

## 5. Evaluate the infrared–visible model

Use the bundled paper checkpoint for the fixed infrared–visible test. For your own trained model, pass `checkpoint/latest.pth` or a checkpoint from your training run.

```bash
python test.py --checkpoint checkpoint/gsrdnet_ir_visible.pth --manifest data/fixed_test_standard/test_manifest.csv --device cuda --visualize 0
```

By default the script evaluates all 400 pairs with a keypoint cap of 2,048 per image. The `results/test400/` directory contains `metrics.csv` (per-pair metrics), `summary.json` (aggregate metrics), and `saved_results/` (keypoints, matches, and transforms). `--visualize 3` also exports the first three matching and checkerboard images under `Figure/test400/`. Pass `--output_dir` and, when plotting, `--figure_dir` with fresh paths when repeating a run.

For a quick evaluation of the first three pairs, use the same manifest with `--max_samples 3 --output_dir results/smoke --visualize 0`. The run is marked diagnostic.

CMR and NCM count pre-RANSAC matches whose ground-truth projection error is strictly below 4 pixels. The RANSAC inlier threshold is inclusive at 4 pixels in the moving image coordinate system. SR@4 uses a four-corner RMSE strictly below 4 pixels. The test command reports registration accuracy and can save figures. The paper's separate runtime benchmark requires its own timing protocol.

## Repository layout

| Path | Purpose |
| --- | --- |
| `train.py` | Train the infrared–visible model and save checkpoints |
| `test.py` | Evaluate a checkpoint on the fixed infrared–visible test set |
| `evaluate.py` | Load test inputs and run registration for `test.py` |
| `configs/gsrd_net.yaml` | Configure training and evaluation |
| `datasets/`, `models/`, `losses/`, `utils/` | Data loading, model, losses, and utilities used by the two entry points |

