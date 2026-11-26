"""
COMP 4610SEF Final Year Project
Memory-Efficient Few-Shot Anomaly Detection with DINOv2
Script: Quick Single-Pair Demo & Heatmap Generator (v2)
Author: Chan Wai Nok
"""

import os
import glob
import argparse
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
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


def preprocess_pil(pil_img: Image.Image, res: int = 448) -> torch.Tensor:
    img_resized = pil_img.resize((res, res), Image.Resampling.BICUBIC)
    arr = np.asarray(img_resized, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def create_synthetic_industrial_pair(res: int = 448):
    def make_base_pcb(seed_offset=0):
        local_rng = np.random.default_rng(42 + seed_offset)
        img = Image.new("RGB", (res, res), (24, 30, 36))
        draw = ImageDraw.Draw(img)
        margin = int(res * 0.14)
        draw.rounded_rectangle(
            [margin, margin, res - margin, res - margin],
            radius=18, fill=(18, 105, 62), outline=(190, 165, 60), width=4,
        )
        step = int(res * 0.06)
        for x_pos in range(margin + step, res - margin - step, step):
            draw.line([(x_pos, margin + 16), (x_pos, res - margin - 16)], fill=(55, 150, 90), width=2)
        for y_pos in range(margin + step, res - margin - step, step):
            draw.line([(margin + 16, y_pos), (res - margin - 16, y_pos)], fill=(55, 150, 90), width=2)
            for x_pos in range(margin + step, res - margin - step, step * 2):
                draw.ellipse([x_pos - 4, y_pos - 4, x_pos + 4, y_pos + 4], fill=(215, 185, 70))

        arr = np.asarray(img, dtype=np.float32)
        fg_noise = local_rng.normal(0, 28.0, size=arr.shape).astype(np.float32)
        mask = np.zeros((res, res, 1), dtype=np.float32)
        mask[margin:res - margin, margin:res - margin, :] = 1.0
        arr = np.clip(arr + fg_noise * mask, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)

    ref_img = make_base_pcb(0)
    test_img = make_base_pcb(1)
    draw_test = ImageDraw.Draw(test_img)
    cx, cy = int(res * 0.56), int(res * 0.44)
    draw_test.line([(cx - 28, cy - 22), (cx + 26, cy + 20)], fill=(245, 70, 50), width=6)
    draw_test.ellipse([cx - 10, cy - 10, cx + 12, cy + 12], fill=(250, 220, 90))
    return ref_img, test_img.filter(ImageFilter.GaussianBlur(radius=0.6))


def find_dataset_images(root_dir: str, shots: int = 2):
    if not root_dir or not os.path.exists(root_dir):
        return None, None
    all_files = []
    for ext in ("*.JPG", "*.jpg", "*.png", "*.PNG"):
        all_files.extend(glob.glob(os.path.join(root_dir, "**", ext), recursive=True))
    valid = [p for p in all_files if "ground_truth" not in p.lower() and "mask" not in p.lower()]
    if len(valid) < 2:
        return None, None
    pcb_pool = [p for p in valid if "pcb" in p.lower()]
    pool = pcb_pool if len(pcb_pool) >= (shots + 1) else valid
    normals = [p for p in pool if "normal" in p.lower() or "good" in p.lower()]
    anomalies = [p for p in pool if "anomaly" in p.lower() or "bad" in p.lower()]
    if len(normals) >= shots and len(anomalies) >= 1:
        return normals[:shots], anomalies[0]
    return pool[:shots], pool[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", type=str, default="./VisA")
    parser.add_argument("--resolution", type=int, default=448, choices=[448, 672])
    parser.add_argument("--shots", type=int, default=2)
    parser.add_argument("--rotations", type=int, default=8)
    parser.add_argument("--tau", type=float, default=0.985)
    parser.add_argument("--budget", type=float, default=0.15)
    parser.add_argument("--offline_fast", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    profiler = MemoryBankProfiler(device=device)
    patches_per_img = (args.resolution // 14) ** 2

    ref_paths, test_path = find_dataset_images(args.dataset_dir, shots=args.shots)
    if ref_paths is not None:
        ref_imgs = [Image.open(p).convert("RGB") for p in ref_paths]
        test_img = Image.open(test_path).convert("RGB")
    else:
        base_ref, test_img = create_synthetic_industrial_pair(args.resolution)
        ref_imgs = [base_ref for _ in range(args.shots)]

    angles = np.linspace(0, 360, args.rotations, endpoint=False) if args.rotations > 1 else [0.0]
    tensors = [preprocess_pil(rotate_image_border_fill(im, a), args.resolution) for im in ref_imgs for a in angles]
    batch = torch.cat(tensors, dim=0).to(device)
    test_batch = preprocess_pil(test_img, args.resolution).to(device)

    if not args.offline_fast:
        try:
            model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False).to(device)
            model.eval()
            with torch.no_grad():
                raw_bank = F.normalize(model.forward_features(batch)["x_norm_patchtokens"].reshape(-1, 384), p=2, dim=-1)
                query_feats = F.normalize(model.forward_features(test_batch)["x_norm_patchtokens"].squeeze(0), p=2, dim=-1)
        except Exception:
            args.offline_fast = True

    if args.offline_fast:
        torch.manual_seed(42)
        proj = F.normalize(torch.randn(3 * 14 * 14, 384, device=device), p=2, dim=0)
        raw_bank = F.normalize(torch.matmul(F.unfold(batch, 14, stride=14).transpose(1, 2), proj).reshape(-1, 384), p=2, dim=-1)
        query_feats = F.normalize(torch.matmul(F.unfold(test_batch, 14, stride=14).transpose(1, 2), proj).squeeze(0), p=2, dim=-1)

    base_p, base_st = profiler.profile_call(blocked_cosine_knn, query_feats, raw_bank)
    base_sc, hm_base = compute_image_and_pixel_scores(base_p, args.resolution, sigma=4.0)

    s1_bank, _ = profiler.profile_call(stage1_redundancy_filter, raw_bank, tau=args.tau, apply_pca_mask=True, patches_per_image=patches_per_img)
    target_v = min(int(raw_bank.size(0) * args.budget), int(s1_bank.size(0) * 0.45))
    s2_ratio = max(0.05, min(0.95, target_v / max(1, s1_bank.size(0))))
    kc_bank, _ = profiler.profile_call(stage2_coreset_subsampling, s1_bank, budget_ratio=s2_ratio, method="k_center")
    matcher, _ = profiler.profile_call(TwoPassHierarchicalMatcher, kc_bank, centroid_ratio=0.10, candidate_ratio=0.30)
    s3_p, s3_st = profiler.profile_call(matcher.query, query_feats)
    s3_sc, hm_s3 = compute_image_and_pixel_scores(s3_p, args.resolution, sigma=4.0)

    red = (1.0 - kc_bank.size(0) / raw_bank.size(0)) * 100.0
    print(f"Baseline |M|={raw_bank.size(0)} ({base_st['latency_ms']:.2f} ms, score={base_sc:.4f}) -> "
          f"3-Stage |M|={kc_bank.size(0)} (-{red:.1f}%, {s3_st['latency_ms']:.2f} ms, score={s3_sc:.4f})")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(test_img.resize((args.resolution, args.resolution)))
    axes[0].set_title("1. Defective Query")
    axes[0].axis("off")
    axes[1].imshow(test_img.resize((args.resolution, args.resolution)))
    axes[1].imshow(hm_base.cpu().numpy(), cmap="jet", alpha=0.55)
    axes[1].set_title(f"2. Baseline (|M|={raw_bank.size(0)})")
    axes[1].axis("off")
    axes[2].imshow(test_img.resize((args.resolution, args.resolution)))
    axes[2].imshow(hm_s3.cpu().numpy(), cmap="jet", alpha=0.55)
    axes[2].set_title(f"3. 3-Stage (-{red:.0f}%)")
    axes[2].axis("off")
    plt.tight_layout()
    plt.savefig("v2_demo_heatmap.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
