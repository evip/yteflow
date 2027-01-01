"""ISIC 2024 dataset utilities: leak-free patient-level splits and HDF5/latent loaders."""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset
from torchvision import transforms

logger = logging.getLogger(__name__)


def build_image_transform(
    image_size: int = 256,
    normalize_mode: str = "vae",
    is_train: bool = False,
) -> transforms.Compose:
    """Create torchvision transforms for VAE/generative [-1, 1] or ImageNet models."""
    ops: List[Any] = [
        transforms.Resize(
            (image_size, image_size),
            interpolation=transforms.InterpolationMode.BICUBIC,
        )
    ]
    if is_train:
        ops.extend(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
            ]
        )
    ops.append(transforms.ToTensor())

    if normalize_mode == "vae":
        # Map [0, 1] -> [-1, 1] expected by Stable Diffusion VAE
        ops.append(transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]))
    elif normalize_mode == "imagenet":
        ops.append(
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            )
        )
    elif normalize_mode == "zero_one":
        pass
    else:
        raise ValueError(f"Unsupported normalize_mode: {normalize_mode}")

    return transforms.Compose(ops)


def create_patient_level_splits(
    metadata_csv: str | Path,
    output_csv: Optional[str | Path] = None,
    n_splits: int = 5,
    val_fold: int = 0,
    test_fold: int = 1,
    seed: int = 42,
) -> pd.DataFrame:
    """Create StratifiedGroupKFold splits strictly grouped by `patient_id`.

    Guarantees zero patient overlap between train, val, and test splits.
    """
    if val_fold == test_fold:
        raise ValueError("val_fold and test_fold must be distinct.")
    if not (0 <= val_fold < n_splits and 0 <= test_fold < n_splits):
        raise ValueError(f"val_fold ({val_fold}) and test_fold ({test_fold}) must be in [0, {n_splits}).")

    df = pd.read_csv(metadata_csv, low_memory=False)
    required_cols = {"isic_id", "target", "patient_id"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Metadata CSV missing required columns: {sorted(missing)}")

    split_df = df[["isic_id", "patient_id", "target"]].copy()
    split_df["target"] = split_df["target"].astype(int)

    # Fill any missing patient_id with its own unique isic_id so distinct unknowns are never merged
    missing_pid = split_df["patient_id"].isna() | (split_df["patient_id"].astype(str).str.strip() == "")
    if missing_pid.any():
        logger.warning("Found %d rows with missing patient_id; using isic_id as fallback group.", int(missing_pid.sum()))
        split_df.loc[missing_pid, "patient_id"] = "UNKNOWN_" + split_df.loc[missing_pid, "isic_id"].astype(str)
    split_df["patient_id"] = split_df["patient_id"].astype(str)

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    split_df["fold"] = -1
    for fold_idx, (_, val_idx) in enumerate(
        sgkf.split(split_df, split_df["target"].values, groups=split_df["patient_id"].values)
    ):
        split_df.iloc[val_idx, split_df.columns.get_loc("fold")] = fold_idx

    if (split_df["fold"] < 0).any():
        raise RuntimeError("Some samples were not assigned to any fold.")

    split_df["split"] = "train"
    split_df.loc[split_df["fold"] == val_fold, "split"] = "val"
    split_df.loc[split_df["fold"] == test_fold, "split"] = "test"

    # Strict leak check across patient_id
    train_p = set(split_df.loc[split_df["split"] == "train", "patient_id"])
    val_p = set(split_df.loc[split_df["split"] == "val", "patient_id"])
    test_p = set(split_df.loc[split_df["split"] == "test", "patient_id"])
    assert train_p.isdisjoint(val_p), "Patient leakage detected between train and val!"
    assert train_p.isdisjoint(test_p), "Patient leakage detected between train and test!"
    assert val_p.isdisjoint(test_p), "Patient leakage detected between val and test!"

    if output_csv is not None:
        out_path = Path(output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        split_df.to_csv(tmp_path, index=False)
        tmp_path.replace(out_path)
        logger.info("Saved patient-level splits to: %s", out_path)

    for split_name in ("train", "val", "test"):
        sub = split_df[split_df["split"] == split_name]
        logger.info(
            "Split %-5s | total=%7d | malignant=%4d | patients=%5d",
            split_name,
            len(sub),
            int((sub["target"] == 1).sum()),
            int(sub["patient_id"].nunique()),
        )

    return split_df


def select_generative_subset(
    splits_df: pd.DataFrame,
    split: str = "train",
    subset_mode: str = "balanced",
    neg_to_pos_ratio: int = 4,
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Filter a split for generative modeling (balanced, malignant_only, or all)."""
    sub = splits_df[splits_df["split"] == split].copy().reset_index(drop=True)
    if sub.empty:
        raise ValueError(f"No rows found for split='{split}'.")

    rng = np.random.default_rng(seed)
    pos_df = sub[sub["target"] == 1]
    neg_df = sub[sub["target"] == 0]

    if subset_mode == "malignant_only":
        selected = pos_df.copy()
    elif subset_mode == "balanced":
        n_pos = len(pos_df)
        n_neg_target = min(len(neg_df), max(n_pos * neg_to_pos_ratio, n_pos))
        if n_neg_target > 0:
            neg_idx = rng.choice(len(neg_df), size=n_neg_target, replace=False)
            selected = pd.concat([pos_df, neg_df.iloc[neg_idx]], ignore_index=True)
        else:
            selected = pos_df.copy()
    elif subset_mode == "all":
        selected = sub.copy()
    else:
        raise ValueError(f"Unsupported subset_mode: {subset_mode}")

    # Deterministic shuffle
    perm = rng.permutation(len(selected))
    selected = selected.iloc[perm].reset_index(drop=True)

    if max_samples is not None and len(selected) > max_samples:
        # Preserve class stratification in debug subsets when possible
        pos_sel = selected[selected["target"] == 1]
        neg_sel = selected[selected["target"] == 0]
        if len(pos_sel) > 0 and len(neg_sel) > 0:
            n_pos_keep = min(len(pos_sel), max(1, max_samples // 2))
            n_neg_keep = min(len(neg_sel), max_samples - n_pos_keep)
            selected = pd.concat(
                [pos_sel.iloc[:n_pos_keep], neg_sel.iloc[:n_neg_keep]],
                ignore_index=True,
            )
            perm2 = rng.permutation(len(selected))
            selected = selected.iloc[perm2].reset_index(drop=True)
        else:
            selected = selected.iloc[:max_samples].reset_index(drop=True)

    return selected


def _decode_hdf5_image(raw_entry: Any) -> Image.Image:
    """Decode an ISIC 2024 HDF5 entry (JPEG bytes or RGB ndarray) into PIL RGB."""
    if isinstance(raw_entry, (bytes, bytearray, np.bytes_)):
        return Image.open(io.BytesIO(bytes(raw_entry))).convert("RGB")
    if isinstance(raw_entry, np.ndarray):
        if raw_entry.ndim == 3 and raw_entry.shape[-1] in (3, 4):
            return Image.fromarray(raw_entry.astype(np.uint8)).convert("RGB")
        # Raw byte buffer stored as 1D uint8 array or scalar numpy bytes
        return Image.open(io.BytesIO(raw_entry.tobytes())).convert("RGB")
    return Image.open(io.BytesIO(bytes(raw_entry))).convert("RGB")


class ISIC2024Dataset(Dataset):
    """PyTorch Dataset reading ISIC 2024 images from Google Drive HDF5 or folder.

    Lazily opens the HDF5 handle inside each DataLoader worker process so
    multiprocessing (`num_workers > 0`) works cleanly on Google Colab.
    """

    def __init__(
        self,
        metadata_df: pd.DataFrame,
        hdf5_path: Optional[str | Path] = None,
        image_dir: Optional[str | Path] = None,
        transform: Optional[Callable[[Image.Image], torch.Tensor]] = None,
        image_size: int = 256,
        normalize_mode: str = "vae",
    ) -> None:
        if hdf5_path is None and image_dir is None:
            raise ValueError("Either hdf5_path or image_dir must be provided.")

        self.df = metadata_df.reset_index(drop=True)
        self.hdf5_path = Path(hdf5_path) if hdf5_path is not None else None
        self.image_dir = Path(image_dir) if image_dir is not None else None
        self.transform = transform or build_image_transform(
            image_size=image_size,
            normalize_mode=normalize_mode,
            is_train=False,
        )

        self.isic_ids = self.df["isic_id"].astype(str).tolist()
        self.labels = self.df["target"].astype(int).tolist()
        self.patient_ids = (
            self.df["patient_id"].astype(str).tolist()
            if "patient_id" in self.df.columns
            else ["unknown"] * len(self.df)
        )
        self._h5_handle: Optional[h5py.File] = None

    def _get_h5(self) -> h5py.File:
        if self._h5_handle is None:
            assert self.hdf5_path is not None
            self._h5_handle = h5py.File(self.hdf5_path, "r", locking=False)
        return self._h5_handle

    def close(self) -> None:
        if self._h5_handle is not None:
            try:
                self._h5_handle.close()
            except Exception:
                pass
            self._h5_handle = None

    def __del__(self) -> None:
        self.close()

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state["_h5_handle"] = None
        return state

    def __len__(self) -> int:
        return len(self.isic_ids)

    def _load_pil(self, isic_id: str) -> Image.Image:
        if self.hdf5_path is not None:
            hf = self._get_h5()
            return _decode_hdf5_image(hf[isic_id][()])

        assert self.image_dir is not None
        for ext in (".jpg", ".jpeg", ".png"):
            p = self.image_dir / f"{isic_id}{ext}"
            if p.exists():
                return Image.open(p).convert("RGB")
        raise FileNotFoundError(f"Image for {isic_id} not found in {self.image_dir}")

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        isic_id = self.isic_ids[idx]
        img = self._load_pil(isic_id)
        tensor = self.transform(img)
        return {
            "image": tensor,
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
            "isic_id": isic_id,
            "patient_id": self.patient_ids[idx],
        }


class LatentCacheDataset(Dataset):
    """Fast GPU-friendly Dataset reading pre-encoded VAE latents `.pt` from Drive."""

    def __init__(
        self,
        cache_path: str | Path,
        max_samples: Optional[int] = None,
        target_class: Optional[int] = None,
    ) -> None:
        self.cache_path = Path(cache_path)
        if not self.cache_path.exists():
            raise FileNotFoundError(f"Latent cache file not found on Drive: {self.cache_path}")

        payload = torch.load(self.cache_path, map_location="cpu", weights_only=False)
        latents: torch.Tensor = payload["latents"]
        labels: torch.Tensor = payload["labels"].long()
        isic_ids: List[str] = list(payload.get("isic_ids", [f"sample_{i}" for i in range(len(labels))]))
        patient_ids: List[str] = list(payload.get("patient_ids", ["unknown"] * len(labels)))
        self.metadata: Dict[str, Any] = dict(payload.get("metadata", {}))

        indices = torch.arange(len(labels))
        if target_class is not None:
            indices = indices[labels == int(target_class)]

        if max_samples is not None and len(indices) > max_samples:
            # Keep both classes represented when target_class is None
            if target_class is None:
                pos_idx = indices[labels[indices] == 1]
                neg_idx = indices[labels[indices] == 0]
                if len(pos_idx) > 0 and len(neg_idx) > 0:
                    n_pos = min(len(pos_idx), max(1, max_samples // 2))
                    n_neg = min(len(neg_idx), max_samples - n_pos)
                    indices = torch.cat([pos_idx[:n_pos], neg_idx[:n_neg]], dim=0)
                else:
                    indices = indices[:max_samples]
            else:
                indices = indices[:max_samples]

        idx_list = indices.tolist()
        self.latents = latents[indices]
        self.labels = labels[indices]
        self.isic_ids = [isic_ids[i] for i in idx_list]
        self.patient_ids = [patient_ids[i] for i in idx_list]

    def __len__(self) -> int:
        return int(self.latents.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.latents[idx].float(), self.labels[idx]
