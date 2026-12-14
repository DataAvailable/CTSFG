# CTSFG

## 1. Mapping Between the Paper Method and the Code

| Paper component | Code location |
|---|---|
| Static branch: U-Net background removal → cropping → Gabor texture enhancement → CNN → `F_static` | `ctsfg/models/unet.py`, `ctsfg/segmentation.py`, `ctsfg/data/preprocess.py` (`gabor_enhance`), `ctsfg/models/static_encoder.py`, `ctsfg/models/ctsfg.py::encode` |
| Static frame: the 8th frame (zero-based index 7) in each 16-frame window | `ctsfg/data/dataset.py::ClipDataset.static_offset / _static_frame` |
| Dynamic branch: grayscale conversion + Gaussian filtering (σ=1.5, 5×5) + Laplacian → ROI → select the block with the highest Sobel energy in a 3×3 grid → 64×64 patch | `ctsfg/data/preprocess.py::dynamic_gray / sobel_energy / select_block / extract_dynamic_patch` |
| TSF-ViT: `[CLS]` + 16 patch tokens + learnable 1D positional embeddings → 2-layer Transformer → `[CLS]` output | `ctsfg/models/vit.py::TSFViT` |
| Dimension alignment and attention-based fusion (Eqs. 4–6) | `ctsfg/models/fusion.py::AttentionFusion` (`MeanFusion` is used as a baseline) |
| Pair sampling + supervised contrastive loss (Eq. 5, Algorithm 2) | `ctsfg/data/sampling.py::PairBatchSampler`, `ctsfg/losses.py::supervised_contrastive_loss` |
| Fit PCA using the encoder/fusion checkpoint at epoch 30, then keep PCA fixed | `ctsfg/train.py::Trainer.fit` (`fit_pca` is called at the end of warm-up; for the `small` configuration, this is epoch 10), `ctsfg/models/classifier.py::TorchPCA` |
| PCA dimensionality reduction + a two-layer fully connected classifier (Eqs. 6 and 8) | `ctsfg/models/classifier.py::PCAMLP` |
| Joint loss: `L = L_ce + βL_scl + γL_reg` (Eqs. 7/9) | `ctsfg/train.py::_joint_epoch`, `ctsfg/losses.py::joint_loss` |
| Three-fold cross-wind protocol (F1/F2/F3; inner train/validation → refit → test) | `ctsfg/config.py::FOLD_DEFINITIONS`, `ctsfg/experiments/runner.py::run_variant` |
| Metrics M-Acc/M-Pr/M-Re/M-F1 (Eqs. 10–13) and macro-AUC | `ctsfg/metrics.py` |
| Ablation study (Table VII), representation analysis (Table VIII), and branch/input analysis (Table X) | `ctsfg/experiments/variants.py` |
| RQ1 baselines (SVM/LSTM/CNN+LSTM/GCN3) | `ctsfg/baselines.py`, `scripts/run_baselines.py` |
| Streaming (camera-to-edge) evaluation | `scripts/evaluate_streaming.py` |
| Real MIT videos: remote ZIP directory parsing / prefix extraction / H.264 access-unit decoding / green-screen segmentation / caching | `scripts/mit_remote_zip.py`, `ctsfg/data/real.py`, `scripts/build_real_cache.py` |

The paper-scale hyperparameters are specified in `configs/paper.yaml` (ViT dimension 768, 8 heads, PCA after 30 epochs, 100 epochs, batch size of 64 clips/32 pairs, learning rate of 6e-6, etc.). The experiments were actually run on a machine with 4 CPU cores and no GPU, using `configs/small.yaml` (reduced model width and input resolution, 30 epochs, and 64-dimensional PCA).

## 2. Directory Structure

```text
ctsfg/                 Core library (config/utils/data/models/losses/metrics/train/experiments/baselines)
configs/small.yaml     Small-scale configuration for synthetic data on CPU
configs/real.yaml      Configuration for real MIT videos
configs/paper.yaml     Paper-scale configuration
scripts/               Entry points for segmentation training, main experiments, baselines, streaming evaluation, and real-data downloading/caching
ctsfg/data/real.py     Real-video prefix decoding, green-screen segmentation, wrinkle ROI extraction, and cached dataset
data/mit/             Real data: prefix/*.h264part+json, extradata.bin, cache/
checkpoints/           U-Net segmentation weights
results/               Per-run summary.json / runs.json / predictions / checkpoints / logs
```

## 3. Data

### 3.1 Dataset (MIT Fabric Properties Dataset)

This paper uses the MIT Fabric Properties Dataset (Bouman et al., ICCV 2013), which contains 30 fabric types under 3 wind conditions, for a total of 90 videos. The dataset is publicly available at:

```text
https://people.csail.mit.edu/klbouman/pw/data/materialproperties/videos.zip
```

- **Remote ZIP archive:** 13,080,760,083 bytes (13.08 GB), containing 90 members, all in `.mp4` format. The archive uses DEFLATE compression, with a total uncompressed size of 13.11 GB.
- **Metadata:** `material_properties.xls` (3.0 MB) in the same directory contains 30 rows of physical properties, such as thickness and bending stiffness, but **does not provide class names**. `material_properties.zip` contains `matprop.xlsx` and a README; `dl_youtube_videos.sh` is also provided.
- **Videos:** `cloth0001_wind1.mp4` … `cloth0030_wind3.mp4`, with a resolution of 860×852 at 29.97 fps, H.264 High Profile encoding, and the `moov` atom located at the end of each file. Each video is approximately 2–3 minutes long.

### 3.2 Real-Data Pipeline (`ctsfg/data/real.py`)

1. **Decoding:** Extract the avcC extradata from the complete file `cloth0007_wind1.mp4` and save it as `data/mit/extradata.bin`. Parse the 4-byte length-prefixed NAL units in `mdat`, split them into access units at `first_mb_in_slice == 0`, and decode each access unit using PyAV's `CodecContext`. The same extradata can decode the prefixes of all 90 videos. Pixel-wise comparison with full-file decoding confirms that the decoded prefix frames are identical to the corresponding container frames (the difference for frames 0–5 is 0.0).
2. **Segmentation:** Use the green-screen prior. The fabric mask and bounding box are obtained using Lab chromaticity distance in the `(a, b)` channels, the largest connected component, and hole filling. Dark corners and black borders at the image edges are cropped. All 30 classes are usable. Green-screen pixels account for an average of 11.9% (maximum 19.6%) of the static crops, mainly at the four corners of the rectangular bounding boxes around the curved neckline regions.
3. **Wrinkle ROI:** Approximate the ROI as the central 70% of the fabric bounding-box width, shifted downward by 25% of its height to avoid the smooth hanging region near the top. Then apply grayscale conversion, Gaussian filtering (σ=1.5), and Laplacian filtering; resize the result to 96×96; select the 3×3 grid block with the highest Sobel gradient magnitude; and extract a 64×64 patch.
4. **Caching:** `scripts/build_real_cache.py` uniformly samples 16 clips from each video (16 frames per clip, `r=2`, spanning 31 source frames). It caches the static crops (224×224 original and Gabor-enhanced images) and the 96×96 dynamic ROIs for all sampled frames. The cache is stored in `data/mit/cache/videos/*.npz` and occupies approximately 596 MB. It contains 1,440 clips in total (30 classes × 3 wind conditions × 16 clips). The median number of available frames per video is approximately 500; this varies with prefix length, and the minimum is approximately 270 frames.
5. **Labels:** Fabric classes are labeled `cloth0001`–`cloth0030` because the metadata does not provide class names. `wind1`, `wind2`, and `wind3` represent the three wind speeds and serve as domain labels in the three-fold cross-wind evaluation.

## 4. Environment and Dependencies

The environment used for CPU-based verification:

```text
Python 3.12
torch 2.15.0+cpu, torchvision 0.29.2+cpu
numpy 2.5.4
scikit-learn 1.9.1
opencv-python (cv2) 5.0.0
PyYAML (configuration loading)
matplotlib 3.11.2 (plotting curves)
PyAV 19.1.0 (decoding real-video prefixes)
```

Install the dependencies with `pip install -r requirements.txt`. The project can run without a GPU. The number of CPU threads can be controlled through `train.num_threads`.

## 5. How to Run

```bash
# 0) Inspect the remote ZIP archive and download prefixes for the 90 videos (resumable)
python3 scripts/mit_remote_zip.py list        # 90 members, 13.08 GB
python3 scripts/mit_remote_zip.py fetch-prefix --out data/mit/prefix \
    --compressed-bytes 8000000 --uncompressed-bytes 9000000 --videos 4 --connections 24
#    Build the cache of static/dynamic clips (approximately 596 MB, 1,440 clips)
python3 scripts/build_real_cache.py --clips-per-video 16

# 1) Run the three-fold main experiment (including probes and checkpoints)
python3 scripts/run_experiment.py --config configs/real.yaml --variants main --tag real_main

# 1b) Reduced ablation runs (F1, 18 epochs, without refitting; see Section 6.9)
python3 scripts/run_experiment.py --config configs/real.yaml --variants N1,N3,N4,N5 \
    --tag real_table10 --folds F1 --epochs 18 --no-refit --no-probes --no-checkpoints
python3 scripts/run_experiment.py --config configs/real.yaml --variants A,D,G \
    --tag real_table7 --folds F1 --epochs 18 --no-refit --no-probes --no-checkpoints
# Diagnose the no-LayerNorm setting
python3 scripts/run_experiment.py --config configs/real.yaml --variants N5 \
    --tag diag_real_nonorm --folds F1 --epochs 18 --no-refit --no-probes \
    --no-checkpoints model.fusion_norm=false

# 2) Train the U-Net segmentation model (checkpoints/seg_unet.pt; IoU ≈ 1.0 on synthetic masks)
python3 scripts/train_segmentation.py --data data/synthetic --out checkpoints/seg_unet.pt \
    --epochs 8 --frames-per-video 3 --base 16

# 3) Run ablation studies (Tables VII / X / VIII)
python3 scripts/run_experiment.py --config configs/small.yaml --variants table7 \
    --tag abl_table7b --folds F1 --epochs 30 --no-refit --no-probes --no-checkpoints
python3 scripts/run_experiment.py --config configs/small.yaml --variants N1,N3,N4 \
    --tag abl_table10 --folds F1 --epochs 30 --no-refit --no-probes --no-checkpoints
python3 scripts/run_experiment.py --config configs/small.yaml --variants R1,R5 \
    --tag abl_table8 --folds F1 --epochs 30 --no-refit --no-checkpoints

# 4) Run RQ1 baselines (using the same cross-wind splits)
python3 scripts/run_baselines.py --config configs/small.yaml --tag baselines_v3 \
    --folds F1,F2,F3 --epochs 30

# 5) Run streaming evaluation (requires the checkpoint from Step 4)
python3 scripts/evaluate_streaming.py --config configs/small.yaml --tag main_v3 --variant full
```

Results are saved to `results/<tag>/`: `summary.json` (aggregated results), `runs.json` (per-fold/per-seed details), `predictions/*.npz` (logits, labels, and clip metadata), `checkpoints/*.pt`, and `streaming.json`.
