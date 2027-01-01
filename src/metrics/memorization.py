"""Anti-memorization evaluation using frozen DINOv2 embeddings and NNDR.

For each generated image z_gen in X_gen, computes distances to the nearest (d1)
and second-nearest (d2) real training embeddings in X_train:
    NNDR = d1 / (d2 + eps)
A generated sample is classified as memorized if NNDR < tau (e.g., tau in {0.5, 0.6}).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.data.isic_dataset import build_image_transform
from src.utils.drive_paths import atomic_torch_save, resolve_amp_dtype

logger = logging.getLogger(__name__)


class ImagePathDataset(Dataset):
    """Lightweight Dataset loading generated or real PNG/JPEG image files from Drive."""

    def __init__(self, image_paths: Sequence[str | Path], image_size: int = 224) -> None:
        self.image_paths = [Path(p) for p in image_paths]
        self.transform = build_image_transform(
            image_size=image_size,
            normalize_mode="imagenet",
            is_train=False,
        )

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        p = self.image_paths[idx]
        img = Image.open(p).convert("RGB")
        return {
            "image": self.transform(img),
            "isic_id": p.stem,
        }


class DINOv2FeatureExtractor:
    """Frozen DINOv2 backbone extracting L2-normalized image features on GPU."""

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        amp_dtype: str = "bfloat16",
    ) -> None:
        self.model = model.to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device = device
        self.amp_enabled, self.amp_dtype, _ = resolve_amp_dtype(amp_dtype, device)

    @classmethod
    def from_pretrained(
        cls,
        backbone: str = "vit_small_patch14_dinov2.lvd142m",
        device: Optional[torch.device] = None,
        amp_dtype: str = "bfloat16",
    ) -> "DINOv2FeatureExtractor":
        import timm

        dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("Loading frozen DINOv2 backbone via timm: %s", backbone)
        model = timm.create_model(backbone, pretrained=True, num_classes=0)
        return cls(model=model, device=dev, amp_dtype=amp_dtype)

    @torch.inference_mode()
    def extract_dataset(
        self,
        dataset: Dataset,
        batch_size: int = 64,
        num_workers: int = 2,
        desc: str = "Extracting DINOv2 features",
    ) -> Tuple[torch.Tensor, List[str]]:
        """Extract L2-normalized float32 embeddings (N, D) on CPU and corresponding IDs."""
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers if self.device.type == "cuda" else 0,
            pin_memory=(self.device.type == "cuda"),
            drop_last=False,
        )
        feats_list: List[torch.Tensor] = []
        ids_list: List[str] = []

        for batch in tqdm(loader, desc=desc, unit="batch", leave=False):
            images = batch["image"].to(self.device, non_blocking=True)
            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.amp_enabled,
            ):
                emb = self.model(images)
                if emb.ndim > 2:
                    emb = emb.flatten(1)
            emb = F.normalize(emb.float(), p=2, dim=-1)
            feats_list.append(emb.cpu())
            ids_list.extend(list(batch["isic_id"]))

        if not feats_list:
            raise ValueError("Dataset produced zero embeddings.")
        return torch.cat(feats_list, dim=0), ids_list


def load_or_extract_features(
    dataset: Dataset,
    extractor: DINOv2FeatureExtractor,
    cache_path: Optional[str | Path] = None,
    batch_size: int = 64,
    num_workers: int = 2,
    desc: str = "Extracting DINOv2 features",
) -> Tuple[torch.Tensor, List[str]]:
    """Load cached DINOv2 embeddings from Google Drive or compute & cache them."""
    if cache_path is not None:
        cp = Path(cache_path)
        if cp.exists():
            payload = torch.load(cp, map_location="cpu", weights_only=False)
            if len(payload["features"]) == len(dataset):
                logger.info("Loaded cached DINOv2 features (%d) from Drive: %s", len(dataset), cp)
                return payload["features"].float(), list(payload["ids"])
            logger.info("Cached DINOv2 feature count mismatch (%d vs %d); recomputing.", len(payload["features"]), len(dataset))

    features, ids = extractor.extract_dataset(
        dataset=dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        desc=desc,
    )
    if cache_path is not None:
        atomic_torch_save({"features": features.half(), "ids": ids}, cache_path)
        logger.info("Cached DINOv2 features onto Drive: %s", cache_path)
    return features, ids


@torch.inference_mode()
def compute_nndr_metrics(
    train_features: torch.Tensor,
    gen_features: torch.Tensor,
    thresholds: Iterable[float] = (0.5, 0.6),
    distance_metric: str = "euclidean",
    eps: float = 1e-8,
    chunk_size: int = 256,
    device: Optional[torch.device] = None,
    train_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Compute Nearest Neighbor Distance Ratio (NNDR = d1 / d2) and memorization rates.

    Args:
        train_features: Real training embeddings (N_train, D). Must have N_train >= 2.
        gen_features: Generated embeddings (N_gen, D).
        thresholds: NNDR thresholds tau; sample is memorized if NNDR < tau.
        distance_metric: "euclidean" (L2 on unit-norm embeddings) or "cosine" (1 - cos).
        eps: Numerical stabilizer in denominator.
        chunk_size: Batch size over generated samples to control GPU/RAM memory.
        device: Optional CUDA device to accelerate pairwise distance matrix.
        train_ids: Optional real training sample IDs for nearest-neighbor attribution.

    Returns:
        Dictionary containing d1, d2, nndr arrays, summary statistics, and
        memorization rates (%) for each threshold tau.
    """
    if train_features.ndim != 2 or gen_features.ndim != 2:
        raise ValueError("train_features and gen_features must be 2D tensors (N, D).")
    if train_features.shape[1] != gen_features.shape[1]:
        raise ValueError(
            f"Feature dimension mismatch: train={train_features.shape[1]} vs gen={gen_features.shape[1]}."
        )
    if train_features.shape[0] < 2:
        raise ValueError("At least 2 real training features are required to compute d1 and d2.")
    if gen_features.shape[0] < 1:
        raise ValueError("At least 1 generated feature is required.")

    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    metric_l = distance_metric.lower()
    if metric_l not in ("euclidean", "cosine"):
        raise ValueError(f"Unsupported distance_metric '{distance_metric}'. Choose 'euclidean' or 'cosine'.")

    # Normalize onto unit hypersphere for scale-invariant comparisons
    tr = F.normalize(train_features.float(), p=2, dim=-1).to(dev)
    ge = F.normalize(gen_features.float(), p=2, dim=-1).to(dev)

    d1_list: List[torch.Tensor] = []
    d2_list: List[torch.Tensor] = []
    nn1_idx_list: List[torch.Tensor] = []

    for start in range(0, ge.shape[0], chunk_size):
        q = ge[start : start + chunk_size]
        if metric_l == "cosine":
            # Cosine distance in [0, 2]
            dists = (1.0 - (q @ tr.T)).clamp(min=0.0)
        else:
            # Euclidean distance on L2-normalized features
            dists = torch.cdist(q, tr, p=2)
        top2_vals, top2_idx = torch.topk(dists, k=2, dim=1, largest=False, sorted=True)
        d1_list.append(top2_vals[:, 0].cpu())
        d2_list.append(top2_vals[:, 1].cpu())
        nn1_idx_list.append(top2_idx[:, 0].cpu())

    d1 = torch.cat(d1_list, dim=0).numpy()
    d2 = torch.cat(d2_list, dim=0).numpy()
    nn1_idx = torch.cat(nn1_idx_list, dim=0).numpy()
    nndr = d1 / (d2 + eps)

    result: Dict[str, Any] = {
        "num_train": int(train_features.shape[0]),
        "num_generated": int(gen_features.shape[0]),
        "distance_metric": metric_l,
        "mean_d1": float(np.mean(d1)),
        "mean_d2": float(np.mean(d2)),
        "mean_nndr": float(np.mean(nndr)),
        "median_nndr": float(np.median(nndr)),
        "min_nndr": float(np.min(nndr)),
        "memorization_rates": {},
        "d1": d1.tolist(),
        "d2": d2.tolist(),
        "nndr": nndr.tolist(),
    }

    if train_ids is not None:
        result["nearest_train_ids"] = [str(train_ids[int(i)]) for i in nn1_idx]

    for tau in thresholds:
        tau_f = float(tau)
        mem_rate_pct = float(np.mean(nndr < tau_f) * 100.0)
        result["memorization_rates"][f"tau_{tau_f:.2f}"] = mem_rate_pct
        result[f"memorization_rate_pct_tau_{tau_f:.2f}"] = mem_rate_pct

    return result
