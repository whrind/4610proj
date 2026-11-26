r"""
COMP 4610SEF Final Year Project
Memory-Efficient Few-Shot Anomaly Detection with DINOv2
Module: Improved Three-Stage Memory Bank Compression & Scoring (v2.1)
Author: Chan Wai Nok
"""

import math
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from typing import Tuple, Optional


def rotate_image_border_fill(pil_img: Image.Image, angle: float) -> Image.Image:
    """
    Rotates an image by `angle` degrees. For orthogonal angles (0, 90, 180, 270),
    rotation is completely lossless with zero corner padding. For arbitrary angles,
    fills exposed corners with median border color.
    """
    ang_mod = float(angle) % 360.0
    if abs(ang_mod) < 1e-5:
        return pil_img
    if abs(ang_mod - 90.0) < 1e-5:
        return pil_img.transpose(Image.Transpose.ROTATE_90)
    if abs(ang_mod - 180.0) < 1e-5:
        return pil_img.transpose(Image.Transpose.ROTATE_180)
    if abs(ang_mod - 270.0) < 1e-5:
        return pil_img.transpose(Image.Transpose.ROTATE_270)

    arr = np.asarray(pil_img)
    border_pixels = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]], axis=0)
    fill_rgb = tuple(int(c) for c in np.median(border_pixels, axis=0))
    return pil_img.rotate(ang_mod, resample=Image.Resampling.BILINEAR, fillcolor=fill_rgb)


@torch.no_grad()
def compute_adaptive_pca_mask(
    patch_tokens: torch.Tensor,
    threshold_quantile: float = 0.30,
    border_touch_limit: float = 0.30
) -> Tuple[torch.Tensor, bool]:
    """
    Computes 1st-principal-component foreground mask for a single image's patches (N, D).
    Automatically detects multi-object / scattered layouts (e.g., macaroni, capsules):
    if foreground patches heavily touch the outer border (> border_touch_limit),
    returns an all-True mask (`is_scattered=True`) so edge objects are never deleted.
    """
    n_patches = patch_tokens.size(0)
    grid_h = int(round(math.sqrt(n_patches)))
    if grid_h * grid_h != n_patches:
        return torch.ones(n_patches, dtype=torch.bool, device=patch_tokens.device), True

    centered = patch_tokens - patch_tokens.mean(dim=0, keepdim=True)
    _, _, V = torch.pca_lowrank(centered, q=1)
    proj = torch.matmul(centered, V[:, 0])

    proj_2d = proj.view(grid_h, grid_h)
    border_vals = torch.cat([proj_2d[0, :], proj_2d[-1, :], proj_2d[:, 0], proj_2d[:, -1]])
    q1, q3 = grid_h // 4, 3 * grid_h // 4
    center_vals = proj_2d[q1:q3, q1:q3]

    if border_vals.mean() > center_vals.mean():
        proj = -proj
        proj_2d = -proj_2d

    thresh = torch.quantile(proj, threshold_quantile)
    fg_mask = proj >= thresh
    fg_2d = fg_mask.view(grid_h, grid_h)

    border_fg = torch.cat([fg_2d[0, :], fg_2d[-1, :], fg_2d[:, 0], fg_2d[:, -1]]).float().mean().item()
    if border_fg > border_touch_limit:
        return torch.ones(n_patches, dtype=torch.bool, device=patch_tokens.device), True

    return fg_mask, False


@torch.no_grad()
def blocked_cosine_knn(
    queries: torch.Tensor,
    memory_bank: torch.Tensor,
    chunk_size: int = 1024
) -> torch.Tensor:
    """
    Computes exact nearest-neighbour cosine distance:
        s_j = min_{m in M} (1 - q_j^T m)
    """
    queries = F.normalize(queries, p=2, dim=-1)
    memory_bank = F.normalize(memory_bank, p=2, dim=-1)

    min_distances = []
    for i in range(0, queries.size(0), chunk_size):
        q_chunk = queries[i : i + chunk_size]
        sim = torch.matmul(q_chunk, memory_bank.T)
        max_sim, _ = torch.max(sim, dim=-1)
        min_distances.append(1.0 - max_sim)

    return torch.cat(min_distances, dim=0)


@torch.no_grad()
def stage1_redundancy_filter(
    descriptors: torch.Tensor,
    tau: float = 0.985,
    apply_pca_mask: bool = True,
    patches_per_image: Optional[int] = None,
    pca_quantile: float = 0.30
) -> torch.Tensor:
    """
    Stage 1 Compression:
    1. Category-adaptive PCA foreground filtering on reference images.
    2. Greedy cosine deduplication removing redundant descriptors with sim >= tau.
    """
    x = F.normalize(descriptors, p=2, dim=-1)

    if apply_pca_mask and patches_per_image is not None and x.size(0) % patches_per_image == 0:
        fg_chunks = []
        num_imgs = x.size(0) // patches_per_image
        for img_idx in range(num_imgs):
            img_patches = x[img_idx * patches_per_image : (img_idx + 1) * patches_per_image]
            fg_mask, _ = compute_adaptive_pca_mask(img_patches, threshold_quantile=pca_quantile)
            fg_chunks.append(img_patches[fg_mask])
        x = torch.cat(fg_chunks, dim=0)

    if x.size(0) <= 1:
        return x

    kept_blocks = []
    current_buffer = [x[0:1]]
    bank_cache = x[0:1]

    for i in range(1, x.size(0)):
        cand = x[i : i + 1]
        max_sim = torch.max(torch.matmul(cand, bank_cache.T)).item()
        if max_sim < tau:
            current_buffer.append(cand)
            if len(current_buffer) >= 128:
                kept_blocks.extend(current_buffer)
                current_buffer = []
                bank_cache = torch.cat(kept_blocks, dim=0)
            else:
                bank_cache = torch.cat([bank_cache, cand], dim=0)

    if current_buffer:
        kept_blocks.extend(current_buffer)

    return torch.cat(kept_blocks, dim=0)


@torch.no_grad()
def coreset_random(descriptors: torch.Tensor, budget: int, seed: int = 42) -> torch.Tensor:
    descriptors = F.normalize(descriptors, p=2, dim=-1)
    n = descriptors.size(0)
    if budget >= n:
        return descriptors
    g = torch.Generator(device=descriptors.device)
    g.manual_seed(seed)
    perm = torch.randperm(n, generator=g, device=descriptors.device)[:budget]
    return descriptors[perm]


@torch.no_grad()
def coreset_greedy_k_center(descriptors: torch.Tensor, budget: int, seed: int = 42) -> torch.Tensor:
    descriptors = F.normalize(descriptors, p=2, dim=-1)
    n = descriptors.size(0)
    if budget >= n:
        return descriptors

    g = torch.Generator(device=descriptors.device)
    g.manual_seed(seed)
    first_idx = torch.randint(0, n, (1,), generator=g, device=descriptors.device).item()

    selected_indices = [first_idx]
    first_vec = descriptors[first_idx : first_idx + 1]
    min_distances = 1.0 - torch.matmul(descriptors, first_vec.T).squeeze(-1)

    for _ in range(1, budget):
        farthest_idx = torch.argmax(min_distances).item()
        selected_indices.append(farthest_idx)
        new_vec = descriptors[farthest_idx : farthest_idx + 1]
        dist_to_new = 1.0 - torch.matmul(descriptors, new_vec.T).squeeze(-1)
        min_distances = torch.minimum(min_distances, dist_to_new)

    return descriptors[selected_indices]


@torch.no_grad()
def coreset_spherical_kmeans(
    descriptors: torch.Tensor,
    budget: int,
    num_iters: int = 15,
    seed: int = 42
) -> torch.Tensor:
    descriptors = F.normalize(descriptors, p=2, dim=-1)
    n = descriptors.size(0)
    if budget >= n:
        return descriptors

    centroids = coreset_random(descriptors, budget, seed=seed).clone()

    for _ in range(num_iters):
        sim = torch.matmul(descriptors, centroids.T)
        labels = torch.argmax(sim, dim=-1)

        new_centroids = torch.zeros_like(centroids)
        new_centroids.index_add_(0, labels, descriptors)

        counts = torch.bincount(labels, minlength=budget)
        empty_mask = (counts == 0)
        if empty_mask.any():
            new_centroids[empty_mask] = centroids[empty_mask]

        centroids = F.normalize(new_centroids, p=2, dim=-1)

    return centroids


@torch.no_grad()
def stage2_coreset_subsampling(
    descriptors: torch.Tensor,
    budget_ratio: float = 0.20,
    method: str = "k_center",
    seed: int = 42
) -> torch.Tensor:
    budget = max(1, int(round(descriptors.size(0) * budget_ratio)))
    method = method.lower()
    if method == "random":
        return coreset_random(descriptors, budget, seed=seed)
    elif method in ("k_center", "greedy_k_center"):
        return coreset_greedy_k_center(descriptors, budget, seed=seed)
    elif method in ("spherical_kmeans", "kmeans"):
        return coreset_spherical_kmeans(descriptors, budget, seed=seed)
    else:
        raise ValueError(f"Unknown Stage-2 method: {method}")


class TwoPassHierarchicalMatcher:
    def __init__(
        self,
        compressed_bank: torch.Tensor,
        centroid_ratio: float = 0.10,
        candidate_ratio: float = 0.30,
        seed: int = 42
    ):
        self.bank = F.normalize(compressed_bank, p=2, dim=-1)
        self.num_centroids = max(1, int(round(self.bank.size(0) * centroid_ratio)))
        self.candidate_ratio = candidate_ratio
        self.centroids = coreset_spherical_kmeans(
            self.bank, budget=self.num_centroids, num_iters=10, seed=seed
        )

    @torch.no_grad()
    def query(self, query_patches: torch.Tensor) -> torch.Tensor:
        q = F.normalize(query_patches, p=2, dim=-1)
        n = q.size(0)

        coarse_sim = torch.matmul(q, self.centroids.T)
        coarse_dist = 1.0 - torch.max(coarse_sim, dim=-1)[0]

        r = max(1, int(round(n * self.candidate_ratio)))
        if r >= n:
            return blocked_cosine_knn(q, self.bank)

        _, candidate_idx = torch.topk(coarse_dist, k=r, largest=True)
        fine_scores = coarse_dist.clone()
        fine_scores[candidate_idx] = blocked_cosine_knn(q[candidate_idx], self.bank)
        return fine_scores


@torch.no_grad()
def scores_to_smoothed_anomaly_map(
    patch_scores: torch.Tensor,
    resolution: int = 448,
    sigma: float = 4.0
) -> torch.Tensor:
    """
    Arranges patch scores into 2D spatial grid, applies bilinear interpolation
    to `resolution x resolution`, and applies separable 2D Gaussian smoothing
    for pixel-level anomaly localization (Proposal Section 4.1.2).
    """
    grid_size = resolution // 14
    score_2d = patch_scores.view(1, 1, grid_size, grid_size)
    upsampled = F.interpolate(score_2d, size=(resolution, resolution), mode="bilinear", align_corners=False)

    if sigma <= 0:
        return upsampled.squeeze(0).squeeze(0)

    radius = max(1, int(round(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, dtype=upsampled.dtype, device=upsampled.device)
    kernel_1d = torch.exp(-0.5 * (coords / sigma) ** 2)
    kernel_1d = kernel_1d / kernel_1d.sum()

    kernel_x = kernel_1d.view(1, 1, 1, -1)
    kernel_y = kernel_1d.view(1, 1, -1, 1)

    padded_x = F.pad(upsampled, (radius, radius, 0, 0), mode="reflect")
    blurred_x = F.conv2d(padded_x, kernel_x)

    padded_y = F.pad(blurred_x, (0, 0, radius, radius), mode="reflect")
    blurred_xy = F.conv2d(padded_y, kernel_y)

    return blurred_xy.squeeze(0).squeeze(0)


@torch.no_grad()
def compute_image_and_pixel_scores(
    patch_scores: torch.Tensor,
    query_tokens: Optional[torch.Tensor] = None,
    resolution: int = 448,
    sigma: float = 4.0,
    top_percent: float = 0.01,
    apply_query_fg_mask: bool = True
) -> Tuple[float, torch.Tensor]:
    """
    Strictly follows Proposal Section 4.1.2 & AnomalyDINO:
    1. Image-level score = average of highest 1% UNBLURRED patch-level distances
       (optionally masked by adaptive PCA foreground mask on single-object images
       so background glare never inflates top-1% scores).
    2. Pixel-level anomaly map = spatially arranged patch scores -> bilinear
       interpolation -> Gaussian smoothing (sigma=4.0).
    """
    effective_patch_scores = patch_scores.clone()
    if apply_query_fg_mask and query_tokens is not None:
        fg_mask, is_scattered = compute_adaptive_pca_mask(query_tokens, threshold_quantile=0.30)
        if not is_scattered:
            effective_patch_scores = effective_patch_scores * fg_mask.float()

    k_patch = max(1, int(round(effective_patch_scores.numel() * top_percent)))
    img_score = torch.topk(effective_patch_scores, k=k_patch, largest=True).values.mean().item()

    anomaly_map = scores_to_smoothed_anomaly_map(effective_patch_scores, resolution=resolution, sigma=sigma)
    return img_score, anomaly_map