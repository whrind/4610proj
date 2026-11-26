r"""
COMP 4610SEF Final Year Project
Memory-Efficient Few-Shot Anomaly Detection with DINOv2
Script: Full Benchmark Evaluator v2 (Baseline vs. Stage 1 vs. Stage 2 vs. Stage 3)
Author: Chan Wai Nok

Usage:
    # Run on VisA dataset (e.g., 2-shot or 4-shot):
    python eval_visa_v2.py --dataset_dir "D:\Coding\FYP\Dataset\VisA" --shots 2 --budget 0.15

    # Run specific categories first for fast verification:
    python eval_visa_v2.py --dataset_dir "D:\Coding\FYP\Dataset\VisA" --categories pcb1 macaroni2 --shots 2
"""

import os
import csv
import glob
import time
import argparse
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from profiler import MemoryBankProfiler
from compression_stages import (
    rotate_image_border_fill,
    blocked_cosine_knn,
    stage1_redundancy_filter,
    stage2_coreset_subsampling,
    TwoPassHierarchicalMatcher,
    compute_image_and_pixel_scores,
)

VISA_CATEGORIES = [
    "candle", "capsules", "cashew", "chewinggum",
    "fryum", "macaroni1", "macaroni2",
    "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum"
]


def fast_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact AUROC via rank statistics (works without sklearn)."""
    y_true = (y_true > 0).astype(np.int64)
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
    sorted_scores = y_score[order]
    diff = np.r_[True, sorted_scores[1:] != sorted_scores[:-1], True]
    idx = np.flatnonzero(diff)
    for i in range(len(idx) - 1):
        start, end = idx[i], idx[i + 1]
        if end - start > 1:
            ranks[order[start:end]] = 0.5 * (start + 1 + end)
    sum_pos_ranks = ranks[y_true == 1].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def fast_average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Average Precision (AP)."""
    y_true = (y_true > 0).astype(np.int64)
    n_pos = int(y_true.sum())
    if n_pos == 0:
        return 0.0
    order = np.argsort(-y_score)
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted)
    precision = tp / np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    return float((precision * y_sorted).sum() / n_pos)


def fast_f1_max(y_true: np.ndarray, y_score: np.ndarray, num_thresh: int = 200) -> float:
    """Computes maximum F1 score across thresholds."""
    y_true = (y_true > 0)
    n_pos = int(y_true.sum())
    if n_pos == 0:
        return 0.0
    thresholds = np.quantile(y_score, np.linspace(0.50, 0.999, num_thresh))
    best_f1 = 0.0
    for th in np.unique(thresholds):
        pred = y_score >= th
        tp = int((pred & y_true).sum())
        if tp == 0:
            continue
        fp = int((pred & (~y_true)).sum())
        fn = n_pos - tp
        f1 = (2.0 * tp) / (2.0 * tp + fp + fn)
        if f1 > best_f1:
            best_f1 = f1
    return float(best_f1)


def compute_au_pro(masks: np.ndarray, amaps: np.ndarray, max_fpr: float = 0.3, num_thresh: int = 100) -> float:
    """
    Computes Per-Region Overlap (AU-PRO) up to FPR = 0.3 (Proposal Section 4.3).
    `masks`: (N, H, W) binary ground truth; `amaps`: (N, H, W) float anomaly maps.
    """
    anom_indices = [i for i in range(masks.shape[0]) if masks[i].sum() > 0]
    if not anom_indices:
        return 0.0

    try:
        from scipy.ndimage import label as cc_label
        has_scipy = True
    except ImportError:
        has_scipy = False

    regions = []
    for idx in anom_indices:
        gt = (masks[idx] > 0).astype(np.int32)
        if has_scipy:
            labeled, num_comp = cc_label(gt)
            for c_id in range(1, num_comp + 1):
                regions.append((idx, labeled == c_id))
        else:
            regions.append((idx, gt > 0))

    bg_mask = (masks == 0)
    total_bg = int(bg_mask.sum())
    if total_bg == 0 or not regions:
        return 0.0

    lo, hi = float(amaps.min()), float(amaps.max())
    if hi <= lo:
        return 0.0

    thresholds = np.linspace(hi, lo, num_thresh)
    fprs, pros = [0.0], [0.0]

    for th in thresholds:
        pred = amaps >= th
        fpr = float((pred & bg_mask).sum()) / total_bg
        if fpr > max_fpr:
            break
        overlaps = []
        for img_idx, reg_mask in regions:
            reg_area = int(reg_mask.sum())
            if reg_area > 0:
                overlaps.append(float((pred[img_idx] & reg_mask).sum()) / reg_area)
        fprs.append(fpr)
        pros.append(float(np.mean(overlaps)) if overlaps else 0.0)

    if len(fprs) < 2:
        return 0.0
    fprs_arr = np.array(fprs)
    pros_arr = np.array(pros)
    area = np.trapezoid(pros_arr, fprs_arr) if hasattr(np, "trapezoid") else np.trapz(pros_arr, fprs_arr)
    return float(min(1.0, area / max(fprs_arr[-1], 1e-6)))


def preprocess_pil(pil_img: Image.Image, res: int = 448) -> torch.Tensor:
    img_resized = pil_img.resize((res, res), Image.Resampling.BICUBIC)
    arr = np.asarray(img_resized, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def load_category_split(dataset_dir: str, category: str, shots: int = 2, seed: int = 0):
    """
    Loads reference images and test (image_path, label, mask_path) list for a VisA category.
    Supports official `split_csv/1cls.csv` or automatic directory discovery.
    """
    rng = np.random.default_rng(seed)
    split_csv = os.path.join(dataset_dir, "split_csv", "1cls.csv")

    train_normals = []
    test_records = []

    if os.path.exists(split_csv):
        with open(split_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("object") != category:
                    continue
                split_type = row.get("split", "").lower()
                label_str = row.get("label", "").lower()
                rel_img = row.get("image", "")
                rel_mask = row.get("mask", "")
                full_img = os.path.join(dataset_dir, rel_img)
                full_mask = os.path.join(dataset_dir, rel_mask) if rel_mask else None
                if split_type == "train" and label_str == "normal":
                    train_normals.append(full_img)
                elif split_type == "test":
                    is_anom = 1 if label_str != "normal" else 0
                    test_records.append((full_img, is_anom, full_mask if is_anom else None))

    if not train_normals or not test_records:
        cat_dir = os.path.join(dataset_dir, category)
        norm_imgs = sorted(
            glob.glob(os.path.join(cat_dir, "**", "Normal", "*.*"), recursive=True)
            + glob.glob(os.path.join(cat_dir, "**", "good", "*.*"), recursive=True)
        )
        anom_imgs = sorted(
            glob.glob(os.path.join(cat_dir, "**", "Anomaly", "*.*"), recursive=True)
            + glob.glob(os.path.join(cat_dir, "**", "bad", "*.*"), recursive=True)
        )
        norm_imgs = [p for p in norm_imgs if p.lower().endswith((".jpg", ".jpeg", ".png"))]
        anom_imgs = [p for p in anom_imgs if p.lower().endswith((".jpg", ".jpeg", ".png"))]

        perm = rng.permutation(len(norm_imgs))
        ref_paths = [norm_imgs[i] for i in perm[:shots]]
        rem_normals = [norm_imgs[i] for i in perm[shots:shots + 100]]
        for p in rem_normals:
            test_records.append((p, 0, None))
        for p in anom_imgs[:100]:
            m_cand = p.replace("Images", "Masks").rsplit(".", 1)[0] + ".png"
            test_records.append((p, 1, m_cand if os.path.exists(m_cand) else None))
        return ref_paths, test_records

    perm = rng.permutation(len(train_normals))
    ref_paths = [train_normals[i] for i in perm[:shots]]
    return ref_paths, test_records


@torch.no_grad()
def extract_patch_tokens(model, pil_img: Image.Image, res: int, device: str) -> torch.Tensor:
    batch = preprocess_pil(pil_img, res).to(device)
    feats = model.forward_features(batch)["x_norm_patchtokens"].squeeze(0)
    return F.normalize(feats, p=2, dim=-1)


def main():
    parser = argparse.ArgumentParser(description="COMP 4610SEF VisA Benchmark v2")
    parser.add_argument("--dataset_dir", type=str, required=True, help="Path to VisA root folder")
    parser.add_argument("--categories", nargs="+", default=VISA_CATEGORIES, help="Categories to evaluate")
    parser.add_argument("--resolution", type=int, default=448, choices=[448, 672])
    parser.add_argument("--shots", type=int, default=2, help="Few-shot count k (e.g. 2, 4, 8, 16)")
    parser.add_argument("--rotations", type=int, default=4, help="Rotational augmentations A (4=lossless 90-deg, 8=45-deg)")
    parser.add_argument("--tau", type=float, default=0.985, help="Stage-1 cosine threshold (default=0.985)")
    parser.add_argument("--budget", type=float, default=0.15, help="Target total bank ratio B (default=0.15 -> 85% reduction)")
    parser.add_argument("--sigma", type=float, default=4.0, help="Gaussian smoothing sigma (Proposal Sec 4.1.2)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for reference shot sampling")
    parser.add_argument("--max_test_per_class", type=int, default=200, help="Cap test images per class for speed")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    profiler = MemoryBankProfiler(device=device)
    patches_per_img = (args.resolution // 14) ** 2

    print("=" * 88)
    print(" COMP 4610SEF Benchmark v2: Baseline vs. Stage 1 vs. Stage 2 vs. Full 3-Stage")
    print(f" Device: {device.upper()} | Res: {args.resolution} | Shots: {args.shots} (A={args.rotations}) | tau={args.tau} | Budget={int(args.budget*100)}%")
    print("=" * 88)

    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False).to(device)
    model.eval()

    os.makedirs("eval_results", exist_ok=True)
    out_csv = f"eval_results/visa_v2_k{args.shots}_seed{args.seed}.csv"

    rows = []
    vis_samples = {}

    for cat in args.categories:
        ref_paths, test_records = load_category_split(args.dataset_dir, cat, shots=args.shots, seed=args.seed)
        if args.max_test_per_class and len(test_records) > args.max_test_per_class:
            norms = [r for r in test_records if r[1] == 0]
            anoms = [r for r in test_records if r[1] == 1]
            half = args.max_test_per_class // 2
            test_records = norms[:half] + anoms[:half]

        # 1. Build Raw Memory Bank M with border-aware rotations
        t_build0 = time.perf_counter()
        angles = np.linspace(0, 360, args.rotations, endpoint=False) if args.rotations > 1 else [0.0]
        ref_tokens_list = []
        for rp in ref_paths:
            pil_ref = Image.open(rp).convert("RGB")
            for ang in angles:
                rot_pil = rotate_image_border_fill(pil_ref, ang)
                ref_tokens_list.append(extract_patch_tokens(model, rot_pil, args.resolution, device))
        raw_bank = torch.cat(ref_tokens_list, dim=0)
        base_build_ms = (time.perf_counter() - t_build0) * 1000.0

        # 2. Build Stage 1 Bank (Adaptive PCA + Cosine Deduplication)
        s1_bank, s1_stats = profiler.profile_call(
            stage1_redundancy_filter,
            raw_bank,
            tau=args.tau,
            apply_pca_mask=True,
            patches_per_image=patches_per_img,
        )

        # 3. Build Stage 2 Coreset Banks (Greedy k-center & Spherical k-means)
        target_budget_count = max(1, int(round(raw_bank.size(0) * args.budget)))
        s2_ratio = min(1.0, target_budget_count / max(1, s1_bank.size(0)))

        kcenter_bank, kc_stats = profiler.profile_call(
            stage2_coreset_subsampling, s1_bank, budget_ratio=s2_ratio, method="k_center", seed=args.seed
        )
        kmeans_bank, km_stats = profiler.profile_call(
            stage2_coreset_subsampling, s1_bank, budget_ratio=s2_ratio, method="spherical_kmeans", seed=args.seed
        )

        # 4. Build Stage 3 Two-Pass Hierarchical Matcher on k-center bank
        matcher_s3, s3_init_stats = profiler.profile_call(
            TwoPassHierarchicalMatcher, kcenter_bank, centroid_ratio=0.10, candidate_ratio=0.30, seed=args.seed
        )

        variants = ["baseline", "stage1", "s2_kcenter", "s2_kmeans", "s3_twopass"]
        img_scores = {v: [] for v in variants}
        latencies = {v: [] for v in variants}
        gt_labels = []
        gt_masks = []
        amaps_base = []
        amaps_s3 = []

        for img_p, is_anom, mask_p in test_records:
            pil_q = Image.open(img_p).convert("RGB")
            q_tokens = extract_patch_tokens(model, pil_q, args.resolution, device)

            if is_anom == 1 and mask_p and os.path.exists(mask_p):
                m_pil = Image.open(mask_p).convert("L").resize((args.resolution, args.resolution), Image.Resampling.NEAREST)
                m_arr = (np.asarray(m_pil) > 0).astype(np.uint8)
            else:
                m_arr = np.zeros((args.resolution, args.resolution), dtype=np.uint8)

            gt_labels.append(is_anom)
            gt_masks.append(m_arr)

            for v_name, bank_or_matcher in [
                ("baseline", raw_bank),
                ("stage1", s1_bank),
                ("s2_kcenter", kcenter_bank),
                ("s2_kmeans", kmeans_bank),
                ("s3_twopass", matcher_s3),
            ]:
                t_q0 = time.perf_counter()
                if v_name == "s3_twopass":
                    p_dist = bank_or_matcher.query(q_tokens)
                else:
                    p_dist = blocked_cosine_knn(q_tokens, bank_or_matcher)
                sc, amap = compute_image_and_pixel_scores(
                    p_dist, query_tokens=q_tokens, resolution=args.resolution, sigma=args.sigma
                )
                if device == "cuda":
                    torch.cuda.synchronize()
                q_ms = (time.perf_counter() - t_q0) * 1000.0

                img_scores[v_name].append(sc)
                latencies[v_name].append(q_ms)

                if v_name == "baseline":
                    amaps_base.append(amap.cpu().numpy())
                elif v_name == "s3_twopass":
                    amaps_s3.append(amap.cpu().numpy())

            if cat in ("pcb1", "macaroni2") and is_anom == 1 and cat not in vis_samples:
                vis_samples[cat] = (
                    Image.open(ref_paths[0]).convert("RGB"),
                    pil_q,
                    amaps_base[-1],
                    amaps_s3[-1],
                )

        y_true_img = np.array(gt_labels)
        y_true_px = np.stack(gt_masks, axis=0)
        amaps_base_arr = np.stack(amaps_base, axis=0)
        amaps_s3_arr = np.stack(amaps_s3, axis=0)

        m_base_i = fast_auroc(y_true_img, np.array(img_scores["baseline"]))
        m_s1_i = fast_auroc(y_true_img, np.array(img_scores["stage1"]))
        m_kc_i = fast_auroc(y_true_img, np.array(img_scores["s2_kcenter"]))
        m_km_i = fast_auroc(y_true_img, np.array(img_scores["s2_kmeans"]))
        m_s3_i = fast_auroc(y_true_img, np.array(img_scores["s3_twopass"]))

        m_base_p = fast_auroc(y_true_px.flatten(), amaps_base_arr.flatten())
        m_s3_p = fast_auroc(y_true_px.flatten(), amaps_s3_arr.flatten())

        m_base_f1 = fast_f1_max(y_true_px.flatten(), amaps_base_arr.flatten())
        m_s3_f1 = fast_f1_max(y_true_px.flatten(), amaps_s3_arr.flatten())

        m_base_pro = compute_au_pro(y_true_px, amaps_base_arr)
        m_s3_pro = compute_au_pro(y_true_px, amaps_s3_arr)

        red_s1 = (1.0 - s1_bank.size(0) / raw_bank.size(0)) * 100.0
        red_s3 = (1.0 - kcenter_bank.size(0) / raw_bank.size(0)) * 100.0

        row = {
            "category": cat,
            "raw_vectors": raw_bank.size(0),
            "s1_vectors": s1_bank.size(0),
            "s3_vectors": kcenter_bank.size(0),
            "s1_reduced_pct": round(red_s1, 2),
            "s3_reduced_pct": round(red_s3, 2),
            "base_i_auroc": round(m_base_i, 4),
            "s1_i_auroc": round(m_s1_i, 4),
            "s2_kcenter_i_auroc": round(m_kc_i, 4),
            "s2_kmeans_i_auroc": round(m_km_i, 4),
            "s3_twopass_i_auroc": round(m_s3_i, 4),
            "delta_s3_vs_base": round((m_s3_i - m_base_i) * 100.0, 2),
            "base_p_auroc": round(m_base_p, 4),
            "s3_p_auroc": round(m_s3_p, 4),
            "base_px_f1": round(m_base_f1, 4),
            "s3_px_f1": round(m_s3_f1, 4),
            "base_pro": round(m_base_pro, 4),
            "s3_pro": round(m_s3_pro, 4),
            "base_search_ms": round(float(np.mean(latencies["baseline"])), 2),
            "s3_search_ms": round(float(np.mean(latencies["s3_twopass"])), 2),
        }
        rows.append(row)
        print(
            f"[{cat:<10}] M: {raw_bank.size(0)} -> {kcenter_bank.size(0)} (-{red_s3:.1f}%) | "
            f"I-AUROC Base: {m_base_i:.4f} | S1: {m_s1_i:.4f} | Full 3-Stage: {m_s3_i:.4f} ({row['delta_s3_vs_base']:+.2f}%) | "
            f"PRO: {m_base_pro:.4f} -> {m_s3_pro:.4f}"
        )

    if rows:
        mean_row = {"category": "MEAN"}
        for k in rows[0].keys():
            if k != "category":
                mean_row[k] = round(float(np.mean([r[k] for r in rows])), 4)
        rows.append(mean_row)

        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\n[Saved] Full benchmark CSV saved to: {out_csv}")

        cats = [r["category"] for r in rows[:-1]]
        base_vals = [r["base_i_auroc"] * 100 for r in rows[:-1]]
        s3_vals = [r["s3_twopass_i_auroc"] * 100 for r in rows[:-1]]

        x = np.arange(len(cats))
        w = 0.38
        fig, ax = plt.subplots(figsize=(13, 4.8))
        ax.bar(x - w / 2, base_vals, width=w, label="Baseline AnomalyDINO (100% Bank)", color="#2C4D75")
        ax.bar(x + w / 2, s3_vals, width=w, label=f"Our 3-Stage Compressed (-{mean_row['s3_reduced_pct']:.0f}% Bank)", color="#D9534F")
        ax.set_xticks(x)
        ax.set_xticklabels(cats, rotation=30, ha="right")
        ax.set_ylabel("Image-Level AUROC (%)")
        ax.set_ylim(50, 102)
        ax.set_title(f"VisA {args.shots}-Shot Benchmark: Baseline vs. 3-Stage Memory Compression (Mean I-AUROC: {mean_row['base_i_auroc']*100:.2f}% vs {mean_row['s3_twopass_i_auroc']*100:.2f}%)")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        plt.tight_layout()
        chart_path = "eval_results/visa_v2_summary_chart.png"
        plt.savefig(chart_path, dpi=150)
        plt.close(fig)
        print(f"[Saved] Presentation comparison chart saved to: {chart_path}")

    if vis_samples:
        n_rows = len(vis_samples)
        fig, axes = plt.subplots(n_rows, 4, figsize=(15, 3.8 * n_rows))
        if n_rows == 1:
            axes = np.expand_dims(axes, axis=0)
        for r_i, (c_name, (ref_im, qry_im, hm_b, hm_3)) in enumerate(vis_samples.items()):
            axes[r_i, 0].imshow(ref_im.resize((args.resolution, args.resolution)))
            axes[r_i, 0].set_title(f"[{c_name}] 1. Reference")
            axes[r_i, 0].axis("off")

            axes[r_i, 1].imshow(qry_im.resize((args.resolution, args.resolution)))
            axes[r_i, 1].set_title(f"[{c_name}] 2. Defective Query")
            axes[r_i, 1].axis("off")

            axes[r_i, 2].imshow(qry_im.resize((args.resolution, args.resolution)))
            im2 = axes[r_i, 2].imshow(hm_b, cmap="jet", alpha=0.55)
            axes[r_i, 2].set_title(f"[{c_name}] 3. Baseline Smoothed")
            axes[r_i, 2].axis("off")
            plt.colorbar(im2, ax=axes[r_i, 2], fraction=0.046, pad=0.04)

            axes[r_i, 3].imshow(qry_im.resize((args.resolution, args.resolution)))
            im3 = axes[r_i, 3].imshow(hm_3, cmap="jet", alpha=0.55)
            axes[r_i, 3].set_title(f"[{c_name}] 4. 3-Stage (-85% Bank)")
            axes[r_i, 3].axis("off")
            plt.colorbar(im3, ax=axes[r_i, 3], fraction=0.046, pad=0.04)

        plt.tight_layout()
        hm_out = "eval_results/visa_v2_heatmaps.png"
        plt.savefig(hm_out, dpi=150)
        plt.close(fig)
        print(f"[Saved] Visual heatmaps saved to: {hm_out}")


if __name__ == "__main__":
    main()