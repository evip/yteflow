"""Pre-encode ISIC 2024 images with a frozen Stable Diffusion VAE and cache on Google Drive.

Caching latents (32x32x4) to `/content/drive/MyDrive/yteflow/cache/` reduces
Colab Pro GPU training time from days to hours and supports shard-based resume
stored inside `/content/drive/MyDrive/yteflow/tmp/latent_shards/`.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.isic_dataset import (
    ISIC2024Dataset,
    build_image_transform,
    create_patient_level_splits,
    select_generative_subset,
)
from src.utils.drive_paths import (
    atomic_torch_save,
    load_config,
    resolve_amp_dtype,
    seed_everything,
    select_device,
    setup_drive_workspace,
)

logger = logging.getLogger(__name__)


class VAELatentCodec:
    """Wrapper around a frozen diffusers AutoencoderKL for latent encode/decode."""

    def __init__(
        self,
        vae: Any,
        device: torch.device,
        scaling_factor: Optional[float] = None,
        amp_dtype: str = "bfloat16",
    ) -> None:
        self.vae = vae.to(device).eval()
        for param in self.vae.parameters():
            param.requires_grad_(False)
        self.device = device
        self.amp_enabled, self.amp_dtype, _ = resolve_amp_dtype(amp_dtype, device)
        if scaling_factor is not None:
            self.scaling_factor = float(scaling_factor)
        else:
            self.scaling_factor = float(getattr(getattr(vae, "config", None), "scaling_factor", 0.18215))

    @classmethod
    def from_pretrained(
        cls,
        model_id: str,
        device: torch.device,
        cache_dir: Optional[str | Path] = None,
        scaling_factor: Optional[float] = None,
        amp_dtype: str = "bfloat16",
    ) -> "VAELatentCodec":
        from diffusers import AutoencoderKL

        kwargs: Dict[str, Any] = {}
        if cache_dir is not None:
            kwargs["cache_dir"] = str(cache_dir)
        logger.info("Loading frozen pretrained VAE: %s (cache_dir=%s)", model_id, cache_dir)
        vae = AutoencoderKL.from_pretrained(model_id, **kwargs)
        return cls(vae=vae, device=device, scaling_factor=scaling_factor, amp_dtype=amp_dtype)

    @torch.inference_mode()
    def encode(self, images: torch.Tensor, sample_posterior: bool = False) -> torch.Tensor:
        """Encode images in [-1, 1] of shape (B, 3, H, W) into scaled latents (B, 4, H/8, W/8)."""
        images = images.to(self.device, non_blocking=True)
        with torch.amp.autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype,
            enabled=self.amp_enabled,
        ):
            encoded = self.vae.encode(images)
            dist = encoded.latent_dist if hasattr(encoded, "latent_dist") else encoded
            if sample_posterior and hasattr(dist, "sample"):
                latents = dist.sample()
            elif hasattr(dist, "mean"):
                latents = dist.mean
            else:
                latents = dist
        return latents.float() * self.scaling_factor

    @torch.inference_mode()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode scaled latents (B, 4, h, w) into RGB images in [0, 1]."""
        latents = (latents.to(self.device, non_blocking=True) / self.scaling_factor)
        with torch.amp.autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype,
            enabled=self.amp_enabled,
        ):
            decoded = self.vae.decode(latents)
            imgs = decoded.sample if hasattr(decoded, "sample") else decoded
        imgs = (imgs.float() + 1.0) * 0.5
        return imgs.clamp(0.0, 1.0)


def encode_and_cache_latents(
    dataset: ISIC2024Dataset,
    codec: VAELatentCodec,
    output_path: str | Path,
    tmp_shard_dir: str | Path,
    batch_size: int = 64,
    num_workers: int = 2,
    shard_every_batches: int = 50,
    sample_posterior: bool = False,
    metadata: Optional[Dict[str, Any]] = None,
    resume: bool = True,
) -> Path:
    """Encode an ISIC2024Dataset to float16 latents and save atomically onto Google Drive.

    Intermediate shards are persisted inside `tmp_shard_dir` (on Google Drive)
    so interrupted Colab sessions can resume cleanly.
    """
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    shard_dir = Path(tmp_shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)

    if not resume:
        for old in shard_dir.glob("shard_*.pt"):
            old.unlink(missing_ok=True)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(codec.device.type == "cuda"),
        drop_last=False,
    )

    total_batches = len(loader)
    if total_batches == 0:
        raise ValueError("Cannot cache latents for an empty dataset.")

    # Determine already completed shards when resuming
    completed_shards = sorted(shard_dir.glob("shard_*.pt"))
    start_batch = len(completed_shards) * shard_every_batches
    if start_batch > 0:
        logger.info(
            "Resuming latent caching from batch %d/%d (%d existing shards in %s)",
            start_batch,
            total_batches,
            len(completed_shards),
            shard_dir,
        )

    buf_latents: List[torch.Tensor] = []
    buf_labels: List[torch.Tensor] = []
    buf_isic_ids: List[str] = []
    buf_patient_ids: List[str] = []
    shard_idx = len(completed_shards)

    def _flush_shard(idx: int) -> None:
        if not buf_latents:
            return
        shard_path = shard_dir / f"shard_{idx:05d}.pt"
        atomic_torch_save(
            {
                "latents": torch.cat(buf_latents, dim=0),
                "labels": torch.cat(buf_labels, dim=0),
                "isic_ids": list(buf_isic_ids),
                "patient_ids": list(buf_patient_ids),
            },
            shard_path,
        )
        buf_latents.clear()
        buf_labels.clear()
        buf_isic_ids.clear()
        buf_patient_ids.clear()

    for batch_idx, batch in enumerate(tqdm(loader, desc="Encoding VAE latents", unit="batch")):
        if batch_idx < start_batch:
            continue
        latents = codec.encode(batch["image"], sample_posterior=sample_posterior)
        buf_latents.append(latents.to(dtype=torch.float16, device="cpu"))
        buf_labels.append(batch["label"].to(dtype=torch.long, device="cpu"))
        buf_isic_ids.extend(list(batch["isic_id"]))
        buf_patient_ids.extend(list(batch["patient_id"]))

        if (batch_idx + 1) % shard_every_batches == 0:
            _flush_shard(shard_idx)
            shard_idx += 1

    _flush_shard(shard_idx)

    # Merge all shards into final cache .pt file on Google Drive
    all_shards = sorted(shard_dir.glob("shard_*.pt"))
    merged_latents: List[torch.Tensor] = []
    merged_labels: List[torch.Tensor] = []
    merged_isic_ids: List[str] = []
    merged_patient_ids: List[str] = []

    for sp in all_shards:
        part = torch.load(sp, map_location="cpu", weights_only=False)
        merged_latents.append(part["latents"])
        merged_labels.append(part["labels"])
        merged_isic_ids.extend(part["isic_ids"])
        merged_patient_ids.extend(part["patient_ids"])

    final_payload: Dict[str, Any] = {
        "latents": torch.cat(merged_latents, dim=0),
        "labels": torch.cat(merged_labels, dim=0),
        "isic_ids": merged_isic_ids,
        "patient_ids": merged_patient_ids,
        "metadata": {
            "scaling_factor": codec.scaling_factor,
            "num_samples": len(merged_isic_ids),
            "latent_shape": list(merged_latents[0].shape[1:]),
            **(metadata or {}),
        },
    }
    atomic_torch_save(final_payload, out_file)
    logger.info(
        "Saved %d cached latents (shape=%s) to Google Drive: %s",
        len(merged_isic_ids),
        tuple(final_payload["latents"].shape),
        out_file,
    )

    shutil.rmtree(shard_dir, ignore_errors=True)
    return out_file


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pre-encode ISIC 2024 images into VAE latents cached on Google Drive."
    )
    parser.add_argument("--config", type=str, default="configs/ssfm_isic2024.yaml")
    parser.add_argument("--drive-root", type=str, default=None)
    parser.add_argument("--split", type=str, default="train", choices=["train", "val", "test"])
    parser.add_argument(
        "--subset-mode",
        type=str,
        default=None,
        choices=["balanced", "malignant_only", "all"],
        help="Override data.generative_subset from config.",
    )
    parser.add_argument("--debug", action="store_true", help="Cache only debug.max_samples images.")
    parser.add_argument("--require-gpu", action="store_true", help="Fail if CUDA GPU is unavailable.")
    parser.add_argument("--no-resume", action="store_true", help="Restart shard encoding from scratch.")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args(argv)
    cfg = load_config(args.config, drive_root_override=args.drive_root)
    paths = setup_drive_workspace(cfg, create_dirs=True, configure_env_caches=True)
    seed_everything(int(cfg["experiment"]["seed"]))

    require_gpu = args.require_gpu or bool(cfg["experiment"].get("require_gpu", False))
    device = select_device(cfg["experiment"].get("device", "cuda"), require_gpu=require_gpu)

    data_cfg = cfg["data"]
    vae_cfg = cfg["vae"]

    splits_path = paths["splits_dir"] / data_cfg["splits_filename"]
    if not splits_path.exists():
        splits_df = create_patient_level_splits(
            metadata_csv=paths["raw_dir"] / data_cfg["metadata_filename"],
            output_csv=splits_path,
            n_splits=int(data_cfg["n_splits"]),
            val_fold=int(data_cfg["val_fold"]),
            test_fold=int(data_cfg["test_fold"]),
            seed=int(cfg["experiment"]["seed"]),
        )
    else:
        splits_df = pd.read_csv(splits_path)

    subset_mode = args.subset_mode or data_cfg["generative_subset"]
    max_samples = int(cfg["debug"]["max_samples"]) if args.debug else None
    subset_df = select_generative_subset(
        splits_df,
        split=args.split,
        subset_mode=subset_mode,
        neg_to_pos_ratio=int(data_cfg["neg_to_pos_ratio"]),
        max_samples=max_samples,
        seed=int(cfg["experiment"]["seed"]),
    )

    dataset = ISIC2024Dataset(
        metadata_df=subset_df,
        hdf5_path=paths["raw_dir"] / data_cfg["hdf5_filename"],
        transform=build_image_transform(
            image_size=int(data_cfg["image_size"]),
            normalize_mode="vae",
            is_train=False,
        ),
    )

    codec = VAELatentCodec.from_pretrained(
        model_id=vae_cfg["model_id"],
        device=device,
        cache_dir=paths["hf_cache_dir"],
        scaling_factor=float(vae_cfg["scaling_factor"]),
        amp_dtype=cfg["train"].get("amp_dtype", "bfloat16"),
    )

    cache_filename = (
        vae_cfg["cache_filename"]
        if args.split == "train"
        else f"isic2024_latents_{args.split}.pt"
    )
    if args.debug:
        cache_filename = cache_filename.replace(".pt", "_debug.pt")

    encode_and_cache_latents(
        dataset=dataset,
        codec=codec,
        output_path=paths["cache_dir"] / cache_filename,
        tmp_shard_dir=paths["tmp_dir"] / f"latent_shards_{args.split}",
        batch_size=int(vae_cfg["batch_size"]),
        num_workers=int(data_cfg["num_workers"]),
        metadata={
            "split": args.split,
            "subset_mode": subset_mode,
            "vae_model_id": vae_cfg["model_id"],
            "image_size": int(data_cfg["image_size"]),
        },
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
