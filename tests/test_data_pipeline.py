"""Unit tests for ISIC 2024 patient-level splits, HDF5 loading, and latent caching."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image

from src.data.isic_dataset import (
    ISIC2024Dataset,
    LatentCacheDataset,
    create_patient_level_splits,
    select_generative_subset,
)
from src.data.latent_cache import VAELatentCodec, encode_and_cache_latents


class _DummyVAE(nn.Module):
    """Lightweight Conv VAE mimicking diffusers AutoencoderKL interface."""

    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(scaling_factor=0.18215)
        self.enc = nn.Conv2d(3, 4, kernel_size=8, stride=8)
        self.dec = nn.ConvTranspose2d(4, 3, kernel_size=8, stride=8)

    def encode(self, x: torch.Tensor) -> SimpleNamespace:
        mean = self.enc(x)
        return SimpleNamespace(latent_dist=SimpleNamespace(mean=mean, sample=lambda: mean))

    def decode(self, z: torch.Tensor) -> SimpleNamespace:
        return SimpleNamespace(sample=torch.tanh(self.dec(z)))


def _create_synthetic_isic_drive(tmp_path: Path, num_patients: int = 20, images_per_patient: int = 3):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    hdf5_path = raw_dir / "train-image.hdf5"
    meta_path = raw_dir / "train-metadata.csv"

    rows = []
    rng = np.random.default_rng(123)
    with h5py.File(hdf5_path, "w") as hf:
        idx = 0
        for p in range(num_patients):
            patient_id = f"IP_{p:04d}"
            # Make half of patients have a malignant lesion so StratifiedGroupKFold has >=5 pos groups
            has_mal = p < 10
            for j in range(images_per_patient):
                isic_id = f"ISIC_{idx:06d}"
                target = 1 if (has_mal and j == 0) else 0
                arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
                buf = io.BytesIO()
                Image.fromarray(arr).save(buf, format="JPEG")
                hf.create_dataset(isic_id, data=np.bytes_(buf.getvalue()))
                rows.append({"isic_id": isic_id, "patient_id": patient_id, "target": target})
                idx += 1

    pd.DataFrame(rows).to_csv(meta_path, index=False)
    return hdf5_path, meta_path


def test_patient_level_splits_have_zero_leakage(tmp_path: Path) -> None:
    _, meta_path = _create_synthetic_isic_drive(tmp_path)
    out_csv = tmp_path / "splits" / "patient_splits.csv"

    splits_df = create_patient_level_splits(
        metadata_csv=meta_path,
        output_csv=out_csv,
        n_splits=5,
        val_fold=0,
        test_fold=1,
        seed=42,
    )
    assert out_csv.exists()
    assert set(splits_df["split"].unique()) == {"train", "val", "test"}

    train_p = set(splits_df.loc[splits_df["split"] == "train", "patient_id"])
    val_p = set(splits_df.loc[splits_df["split"] == "val", "patient_id"])
    test_p = set(splits_df.loc[splits_df["split"] == "test", "patient_id"])
    assert train_p.isdisjoint(val_p)
    assert train_p.isdisjoint(test_p)
    assert val_p.isdisjoint(test_p)


def test_hdf5_dataset_and_resumable_latent_cache(tmp_path: Path) -> None:
    hdf5_path, meta_path = _create_synthetic_isic_drive(tmp_path)
    splits_df = create_patient_level_splits(meta_path, n_splits=5, val_fold=0, test_fold=1, seed=42)

    balanced_df = select_generative_subset(
        splits_df,
        split="train",
        subset_mode="balanced",
        neg_to_pos_ratio=2,
        seed=42,
    )
    assert (balanced_df["target"] == 1).sum() > 0
    assert (balanced_df["target"] == 0).sum() > 0

    mal_only_df = select_generative_subset(splits_df, split="train", subset_mode="malignant_only")
    assert (mal_only_df["target"] == 1).all()

    ds = ISIC2024Dataset(
        metadata_df=balanced_df,
        hdf5_path=hdf5_path,
        image_size=64,
        normalize_mode="vae",
    )
    sample = ds[0]
    assert sample["image"].shape == (3, 64, 64)
    assert sample["image"].min() >= -1.01 and sample["image"].max() <= 1.01

    codec = VAELatentCodec(
        vae=_DummyVAE(),
        device=torch.device("cpu"),
        scaling_factor=0.18215,
    )
    cache_file = tmp_path / "cache" / "train_latents.pt"
    shard_dir = tmp_path / "tmp" / "shards"

    encode_and_cache_latents(
        dataset=ds,
        codec=codec,
        output_path=cache_file,
        tmp_shard_dir=shard_dir,
        batch_size=4,
        num_workers=0,
        shard_every_batches=2,
        metadata={"split": "train"},
    )
    assert cache_file.exists()
    assert not shard_dir.exists()

    latent_ds = LatentCacheDataset(cache_file)
    assert len(latent_ds) == len(ds)
    z, y = latent_ds[0]
    assert z.shape == (4, 8, 8)
    assert y.dtype == torch.long

    decoded = codec.decode(z.unsqueeze(0))
    assert decoded.shape == (1, 3, 64, 64)
    assert decoded.min() >= 0.0 and decoded.max() <= 1.0


def test_download_script_verify_only_and_credentials(tmp_path: Path) -> None:
    import json
    from scripts.download_data import load_kaggle_credentials, main as download_main

    _create_synthetic_isic_drive(tmp_path)
    keys_dir = tmp_path / "keys"
    keys_dir.mkdir(parents=True, exist_ok=True)
    key_file = keys_dir / "kaggle.json"
    key_file.write_text(json.dumps({"username": "tester", "key": "secret123"}), encoding="utf-8")

    creds = load_kaggle_credentials(None, [str(key_file)])
    assert creds == {"KAGGLE_USERNAME": "tester", "KAGGLE_KEY": "secret123"}

    download_main(
        [
            "--config",
            "configs/ssfm_isic2024.yaml",
            "--drive-root",
            str(tmp_path),
            "--verify-only",
        ]
    )
    assert (tmp_path / "outputs" / "dataset_manifest.json").exists()
    assert (tmp_path / "splits" / "patient_splits.csv").exists()

