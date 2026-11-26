# COMP 4610SEF — Upgraded Three-Stage Compression & Benchmark Suite (v2)

## What Was Improved in v2?
1. **Gaussian Smoothing + Bilinear Upsampling** (`scores_to_smoothed_anomaly_map`, $\sigma=4.0$): Eliminates single-patch glare noise and boosts I-AUROC and PRO across all categories (Proposal Section 4.1.2).
2. **Category-Adaptive PCA Foreground Masking** (`compute_adaptive_pca_mask`): Automatically detects scattered / multi-object layouts (such as `macaroni1`, `macaroni2`, `capsules`) and avoids masking out foreground objects near image borders (Proposal Section 3.5).
3. **Border-Aware Image Rotation** (`rotate_image_border_fill`): Fills exposed rotation corners with the median border color instead of black `(0,0,0)` triangles.
4. **Full 3-Stage End-to-End Evaluation** (`eval_visa_v2.py`): Evaluates Baseline vs. Stage 1 vs. Stage 2 (`Greedy k-center` & `Spherical k-means`) vs. Full 3-Stage (`Two-Pass k-NN`) in a single run, computing `I-AUROC`, `P-AUROC`, `Pixel-F1-max`, `AU-PRO@0.3`, memory reduction %, and latency, and auto-generating presentation charts.

## How to Run
```bash
# 1. Quick offline check (3 seconds)
python run_compression_demo.py --offline_fast

# 2. Run full 12-category VisA benchmark (generates CSV + presentation charts!)
python eval_visa_v2.py --dataset_dir "D:\Coding\FYP\Dataset\VisA" --shots 2 --budget 0.15

# 3. Higher accuracy setting (4-shot)
python eval_visa_v2.py --dataset_dir "D:\Coding\FYP\Dataset\VisA" --shots 4 --budget 0.15
```
