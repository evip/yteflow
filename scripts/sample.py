#!/usr/bin/env python3
"""Generate synthetic ISIC 2024 skin lesion images using trained SSFM ODE solvers.

Supports NFE = 10, 20, 50 with Euler, Midpoint, or RK4 solvers and saves all
latents, decoded PNGs, preview grids, and manifests directly onto Google Drive
under `/content/drive/MyDrive/yteflow/generated/{exp_name}/nfe_{nfe}/`.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from torchvision.utils import save_image
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train import _latents_to_preview_rgb, find_latest_checkpoint, make_experiment_name
from src.data.latent_cache import VAELatentCodec
from src.models.dit_small import dit_small_from_config
from src.models.flow_matching import OptimalTransportFlowMatching
from src.utils.drive_paths import (
    atomic_torch_save,
    load_config,
    resolve_amp_dtype,
    seed_everything,
    select_device,
    setup_drive_workspace,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("sample")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample synthetic skin lesion images from trained SSFM checkpoints onto Google Drive."
    )
    parser.add_argument("--config", type=str, default="configs/ssfm_isic2024.yaml")
    parser.add_argument("--drive-root", type=str, default=None)
    parser.add_argument("--exp-name", type=str, default=None)
    parser.add_argument("--mask-ratio", type=float, default=None)
    parser.add_argument("--checkpoint", type=str, default=None, help="Explicit checkpoint .pt path.")
    parser.add_argument(
        "--use-raw-weights",
        action="store_true",
        help="Use non-EMA model weights instead of EMA weights.",
    )
    parser.add_argument(
        "--nfe",
        type=int,
        nargs="+",
        default=None,
        help="One or more NFE budgets to sample (default from config: 10 20 50).",
    )
    parser.add_argument(
        "--solver",
        type=str,
        default=None,
        choices=["euler", "midpoint", "rk4"],
        help="ODE solver (default from config).",
    )
    parser.add_argument("--cfg-scale", type=float, default=None, help="Classifier-Free Guidance scale.")
    parser.add_argument("--num-samples", type=int, default=None, help="Total images to generate per NFE.")
    parser.add_argument(
        "--target-class",
        type=str,
        default="1",
        choices=["0", "1", "both"],
        help="Class to generate: 0=benign, 1=malignant (rare lesion), or both.",
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--debug", action="store_true", help="Generate a small batch (16 images) quickly.")
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--no-vae-decode", action="store_true", help="Skip SD VAE decoding (save latent previews).")
    return parser.parse_args(argv)


def _build_class_labels(num_samples: int, target_class: str) -> torch.Tensor:
    if target_class == "0":
        return torch.zeros(num_samples, dtype=torch.long)
    if target_class == "1":
        return torch.ones(num_samples, dtype=torch.long)
    n0 = num_samples // 2
    n1 = num_samples - n0
    return torch.cat([torch.zeros(n0, dtype=torch.long), torch.ones(n1, dtype=torch.long)], dim=0)


def run_sampling(args: argparse.Namespace) -> List[Dict[str, Any]]:
    cfg = load_config(args.config, drive_root_override=args.drive_root)
    paths = setup_drive_workspace(cfg, create_dirs=True, configure_env_caches=True)

    seed = int(args.seed if args.seed is not None else cfg["experiment"]["seed"])
    seed_everything(seed)

    require_gpu = args.require_gpu or bool(cfg["experiment"].get("require_gpu", False))
    device = select_device(cfg["experiment"].get("device", "cuda"), require_gpu=require_gpu)
    amp_enabled, amp_dtype, _ = resolve_amp_dtype(cfg["train"].get("amp_dtype", "bfloat16"), device)

    mask_ratio = float(args.mask_ratio) if args.mask_ratio is not None else float(cfg["ssfm"]["mask_ratio"])
    exp_name = make_experiment_name(cfg, mask_ratio, args.exp_name, debug=args.debug)

    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
    else:
        ckpt_dir = paths["checkpoints_dir"] / exp_name
        best_path = ckpt_dir / "best.pt"
        ckpt_path = best_path if best_path.exists() else find_latest_checkpoint(ckpt_dir)

    if ckpt_path is None or not ckpt_path.exists():
        raise FileNotFoundError(
            f"No checkpoint found for experiment '{exp_name}'. Pass --checkpoint or run scripts/train.py first."
        )

    logger.info("Loading checkpoint from Google Drive: %s", ckpt_path)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    ckpt_cfg = ckpt.get("config", cfg)
    model = dit_small_from_config(ckpt_cfg).to(device)
    if not args.use_raw_weights and "ema" in ckpt and "state_dict" in ckpt["ema"]:
        model.load_state_dict(ckpt["ema"]["state_dict"])
        logger.info("Loaded EMA weights (epoch=%s, mask_ratio=%s).", ckpt.get("epoch"), ckpt.get("mask_ratio"))
    else:
        model.load_state_dict(ckpt["model"])
        logger.info("Loaded raw model weights (epoch=%s).", ckpt.get("epoch"))
    model.eval()

    sampling_cfg = cfg["sampling"]
    nfe_list = args.nfe if args.nfe is not None else ([4] if args.debug else list(sampling_cfg["nfe_list"]))
    solver = args.solver or str(sampling_cfg.get("solver", "rk4"))
    cfg_scale = float(args.cfg_scale if args.cfg_scale is not None else sampling_cfg.get("cfg_scale", 2.0))
    num_samples = int(
        args.num_samples if args.num_samples is not None else (16 if args.debug else sampling_cfg["num_samples_per_class"])
    )
    batch_size = int(args.batch_size if args.batch_size is not None else (8 if args.debug else sampling_cfg["batch_size"]))

    vae_codec: Optional[VAELatentCodec] = None
    if not args.no_vae_decode:
        try:
            vae_codec = VAELatentCodec.from_pretrained(
                model_id=cfg["vae"]["model_id"],
                device=device,
                cache_dir=paths["hf_cache_dir"],
                scaling_factor=float(cfg["vae"]["scaling_factor"]),
                amp_dtype=cfg["train"].get("amp_dtype", "bfloat16"),
            )
        except Exception as exc:
            logger.warning("Could not load SD VAE (%s); falling back to latent RGB previews.", exc)
            vae_codec = None

    flow_matcher = OptimalTransportFlowMatching(
        mask_ratio=float(ckpt.get("mask_ratio", mask_ratio)),
        stratified_time=True,
    )

    m_cfg = ckpt_cfg["model"]
    in_channels = int(m_cfg["in_channels"])
    input_size = int(m_cfg["input_size"])

    labels_all = _build_class_labels(num_samples, args.target_class)
    manifests: List[Dict[str, Any]] = []

    for nfe in nfe_list:
        out_dir = paths["generated_dir"] / exp_name / f"nfe_{nfe}"
        images_dir = out_dir / "images"
        images_dir.mkdir(parents=True, exist_ok=True)

        gen = torch.Generator(device=device.type if device.type == "cuda" else "cpu")
        gen.manual_seed(seed + int(nfe))

        all_latents: List[torch.Tensor] = []
        image_records: List[Dict[str, Any]] = []
        grid_images: List[torch.Tensor] = []
        actual_nfe = nfe
        t0 = time.perf_counter()

        for start in tqdm(range(0, num_samples, batch_size), desc=f"Sampling NFE={nfe} ({solver})"):
            end = min(start + batch_size, num_samples)
            y_batch = labels_all[start:end].to(device)
            latents_batch, actual_nfe = flow_matcher.sample_with_nfe(
                model=model,
                shape=(end - start, in_channels, input_size, input_size),
                nfe=int(nfe),
                solver=solver,
                y=y_batch,
                cfg_scale=cfg_scale,
                device=device,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
                generator=gen,
            )
            all_latents.append(latents_batch.to(dtype=torch.float16, device="cpu"))

            if vae_codec is not None:
                imgs_batch = vae_codec.decode(latents_batch).cpu()
            else:
                imgs_batch = _latents_to_preview_rgb(latents_batch).cpu()

            for offset in range(end - start):
                idx = start + offset
                cls_val = int(labels_all[idx].item())
                img_name = f"gen_{idx:05d}_cls{cls_val}.png"
                img_path = images_dir / img_name
                save_image(imgs_batch[offset], img_path)
                image_records.append(
                    {
                        "filename": img_name,
                        "path": str(img_path),
                        "label": cls_val,
                    }
                )
                if len(grid_images) < 16:
                    grid_images.append(imgs_batch[offset])

        elapsed = time.perf_counter() - t0
        latents_tensor = torch.cat(all_latents, dim=0)
        atomic_torch_save(
            {
                "latents": latents_tensor,
                "labels": labels_all,
                "exp_name": exp_name,
                "checkpoint": str(ckpt_path),
                "mask_ratio": float(ckpt.get("mask_ratio", mask_ratio)),
                "solver": solver,
                "requested_nfe": int(nfe),
                "actual_nfe": int(actual_nfe),
                "cfg_scale": cfg_scale,
            },
            out_dir / "latents.pt",
        )

        if grid_images:
            nrow = max(1, int(math.isqrt(len(grid_images))))
            save_image(torch.stack(grid_images, dim=0), out_dir / "grid_4x4.png", nrow=nrow, padding=2)

        manifest = {
            "exp_name": exp_name,
            "checkpoint": str(ckpt_path),
            "mask_ratio": float(ckpt.get("mask_ratio", mask_ratio)),
            "solver": solver,
            "requested_nfe": int(nfe),
            "actual_nfe": int(actual_nfe),
            "cfg_scale": cfg_scale,
            "num_samples": num_samples,
            "target_class": args.target_class,
            "elapsed_sec": round(elapsed, 3),
            "images_dir": str(images_dir),
            "latents_path": str(out_dir / "latents.pt"),
            "grid_path": str(out_dir / "grid_4x4.png"),
            "images": image_records,
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        logger.info(
            "Generated %d samples (requested NFE=%d, actual NFE=%d, %.1fs) -> %s",
            num_samples,
            nfe,
            actual_nfe,
            elapsed,
            out_dir,
        )
        manifests.append(manifest)

    return manifests


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    run_sampling(args)


if __name__ == "__main__":
    main()
