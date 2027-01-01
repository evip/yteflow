#!/usr/bin/env python3
"""Train Sparsely Supervised Flow Matching (SSFM) with DiT-Small on cached ISIC 2024 latents.

Features:
- Reads cached VAE latents from Google Drive (`/content/drive/MyDrive/yteflow/cache/`).
- Runs on CUDA GPU with `torch.amp.autocast(..., dtype=torch.bfloat16)` on L4/A100
  (automatic float16 + GradScaler fallback if GPU lacks bf16).
- Exponential Moving Average (EMA, decay=0.999).
- Periodic atomic checkpoints every 10 epochs + `latest.pt` + `best.pt` on Google Drive.
- Automatic `--resume` after Colab Pro session disconnects.
- Periodic 4x4 visual sample grids saved directly to Google Drive for phone inspection.
- `--debug` mode (2 epochs on 100 samples) to verify the pipeline before full GPU runs.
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
import yaml
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.isic_dataset import LatentCacheDataset
from src.data.latent_cache import VAELatentCodec
from src.models.dit_small import dit_small_from_config
from src.models.flow_matching import EMAModel, OptimalTransportFlowMatching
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
logger = logging.getLogger("train")


def make_experiment_name(cfg: Dict[str, Any], mask_ratio: float, explicit_name: Optional[str], debug: bool) -> str:
    """Create a deterministic experiment folder name encoding mask_ratio eta."""
    if explicit_name:
        base = explicit_name
    else:
        eta_tag = f"eta{int(round(mask_ratio * 100)):03d}"
        base = f"ssfm_{eta_tag}_dit_small"
    if debug and not base.endswith("_debug"):
        base = f"{base}_debug"
    return base


def find_latest_checkpoint(ckpt_dir: Path) -> Optional[Path]:
    """Return latest.pt if present, otherwise the highest-epoch checkpoint."""
    latest = ckpt_dir / "latest.pt"
    if latest.exists():
        return latest
    epoch_ckpts = sorted(ckpt_dir.glob("epoch_*.pt"))
    if epoch_ckpts:
        return epoch_ckpts[-1]
    return None


def _latents_to_preview_rgb(latents: torch.Tensor) -> torch.Tensor:
    """Fallback visual preview directly from 4-channel latents when VAE decoding is skipped."""
    rgb = latents[:, :3].float()
    flat_min = rgb.amin(dim=(1, 2, 3), keepdim=True)
    flat_max = rgb.amax(dim=(1, 2, 3), keepdim=True)
    return ((rgb - flat_min) / (flat_max - flat_min + 1e-6)).clamp(0.0, 1.0)


@torch.inference_mode()
def generate_and_save_grid(
    ema_model: torch.nn.Module,
    flow_matcher: OptimalTransportFlowMatching,
    cfg: Dict[str, Any],
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    sample_dir: Path,
    epoch: int,
    nfe: int,
    vae_codec: Optional[VAELatentCodec] = None,
) -> Path:
    """Sample a 4x4 grid (8 benign + 8 malignant) and save directly to Google Drive."""
    grid_n = int(cfg["train"].get("sample_grid_size", 16))
    nrow = int(math.isqrt(grid_n))
    nrow = max(1, nrow)

    n_benign = grid_n // 2
    n_malignant = grid_n - n_benign
    y = torch.cat(
        [
            torch.zeros(n_benign, dtype=torch.long, device=device),
            torch.ones(n_malignant, dtype=torch.long, device=device),
        ],
        dim=0,
    )

    m_cfg = cfg["model"]
    shape = (grid_n, int(m_cfg["in_channels"]), int(m_cfg["input_size"]), int(m_cfg["input_size"]))
    gen = torch.Generator(device=device.type if device.type == "cuda" else "cpu")
    gen.manual_seed(int(cfg["experiment"]["seed"]) + 1000)

    latents, actual_nfe = flow_matcher.sample_with_nfe(
        model=ema_model,
        shape=shape,
        nfe=nfe,
        solver=cfg["sampling"].get("solver", "rk4"),
        y=y,
        cfg_scale=float(cfg["train"].get("sample_cfg_scale", 2.0)),
        device=device,
        amp_enabled=amp_enabled,
        amp_dtype=amp_dtype,
        generator=gen,
    )

    if vae_codec is not None:
        images = vae_codec.decode(latents).cpu()
    else:
        images = _latents_to_preview_rgb(latents).cpu()

    sample_dir.mkdir(parents=True, exist_ok=True)
    out_png = sample_dir / f"epoch_{epoch:04d}.png"
    tmp_png = sample_dir / f".epoch_{epoch:04d}.tmp.png"
    save_image(images, tmp_png, nrow=nrow, padding=2)
    tmp_png.replace(out_png)
    logger.info("Saved %dx%d visual sample grid (NFE=%d) to Drive: %s", nrow, nrow, actual_nfe, out_png)
    return out_png


def resolve_latent_cache_path(
    cache_dir: Path,
    cfg: Dict[str, Any],
    explicit_cache: Optional[str],
    debug: bool,
) -> Path:
    if explicit_cache:
        p = Path(explicit_cache)
        if not p.exists():
            raise FileNotFoundError(f"Specified latent cache not found: {p}")
        return p

    default_name = cfg["vae"]["cache_filename"]
    if debug:
        debug_candidate = cache_dir / default_name.replace(".pt", "_debug.pt")
        if debug_candidate.exists():
            return debug_candidate

    full_candidate = cache_dir / default_name
    if full_candidate.exists():
        return full_candidate

    raise FileNotFoundError(
        f"Latent cache not found at {full_candidate}. Run `python -m src.data.latent_cache "
        f"--config configs/ssfm_isic2024.yaml --split train` first to encode ISIC 2024 images onto Google Drive."
    )


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train SSFM DiT-Small on ISIC 2024 cached latents (Google Drive yteflow)."
    )
    parser.add_argument("--config", type=str, default="configs/ssfm_isic2024.yaml")
    parser.add_argument("--drive-root", type=str, default=None)
    parser.add_argument("--cache-path", type=str, default=None, help="Explicit latent cache .pt file.")
    parser.add_argument("--exp-name", type=str, default=None, help="Experiment directory name on Drive.")
    parser.add_argument("--mask-ratio", type=float, default=None, help="Override SSFM mask ratio eta in [0, 1).")
    parser.add_argument("--epochs", type=int, default=None, help="Override total training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override training batch size.")
    parser.add_argument("--lr", type=float, default=None, help="Override AdamW learning rate.")
    parser.add_argument("--resume", action="store_true", help="Auto-resume from latest Drive checkpoint.")
    parser.add_argument("--debug", action="store_true", help="Quick 2-epoch run on 100 samples.")
    parser.add_argument("--require-gpu", action="store_true", help="Fail immediately if CUDA GPU is unavailable.")
    parser.add_argument(
        "--no-vae-decode",
        action="store_true",
        help="Skip downloading/decoding with SD VAE for sample grids (useful for offline smoke tests).",
    )
    return parser.parse_args(argv)


def train_ssfm(args: argparse.Namespace) -> Dict[str, Any]:
    cfg = load_config(args.config, drive_root_override=args.drive_root)
    paths = setup_drive_workspace(cfg, create_dirs=True, configure_env_caches=True)
    seed_everything(int(cfg["experiment"]["seed"]))

    require_gpu = args.require_gpu or bool(cfg["experiment"].get("require_gpu", False))
    device = select_device(cfg["experiment"].get("device", "cuda"), require_gpu=require_gpu)
    amp_enabled, amp_dtype, use_grad_scaler = resolve_amp_dtype(
        cfg["train"].get("amp_dtype", "bfloat16"),
        device,
    )

    mask_ratio = float(args.mask_ratio) if args.mask_ratio is not None else float(cfg["ssfm"]["mask_ratio"])
    cfg["ssfm"]["mask_ratio"] = mask_ratio

    exp_name = make_experiment_name(cfg, mask_ratio, args.exp_name, debug=args.debug)
    cfg["experiment"]["name"] = exp_name

    train_cfg = cfg["train"]
    debug_cfg = cfg["debug"]
    total_epochs = int(args.epochs if args.epochs is not None else (debug_cfg["epochs"] if args.debug else train_cfg["epochs"]))
    batch_size = int(args.batch_size if args.batch_size is not None else (debug_cfg["batch_size"] if args.debug else train_cfg["batch_size"]))
    lr = float(args.lr if args.lr is not None else train_cfg["lr"])
    save_every = int(debug_cfg["save_every_epochs"] if args.debug else train_cfg["save_every_epochs"])
    sample_every = int(debug_cfg["sample_every_epochs"] if args.debug else train_cfg["sample_every_epochs"])
    sample_nfe = int(debug_cfg["sample_nfe"] if args.debug else train_cfg["sample_nfe"])
    max_samples = int(debug_cfg["max_samples"]) if args.debug else None

    ckpt_dir = paths["checkpoints_dir"] / exp_name
    sample_dir = paths["samples_dir"] / exp_name
    log_file = paths["logs_dir"] / f"{exp_name}_train.jsonl"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)

    # Save config snapshot onto Google Drive for reproducibility
    (ckpt_dir / "config_snapshot.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False),
        encoding="utf-8",
    )

    cache_path = resolve_latent_cache_path(paths["cache_dir"], cfg, args.cache_path, debug=args.debug)
    dataset = LatentCacheDataset(cache_path=cache_path, max_samples=max_samples)
    if len(dataset) == 0:
        raise ValueError(f"Latent dataset at {cache_path} is empty.")

    # Auto-align model input spatial size & channels to cached latents
    sample_z, _ = dataset[0]
    cfg["model"]["in_channels"] = int(sample_z.shape[0])
    cfg["model"]["input_size"] = int(sample_z.shape[1])

    effective_batch_size = min(batch_size, len(dataset))
    loader = DataLoader(
        dataset,
        batch_size=effective_batch_size,
        shuffle=True,
        num_workers=int(cfg["data"].get("num_workers", 2)) if device.type == "cuda" else 0,
        pin_memory=(device.type == "cuda"),
        drop_last=(len(dataset) >= effective_batch_size),
    )

    model = dit_small_from_config(cfg).to(device)
    ema = EMAModel(model, decay=float(train_cfg.get("ema_decay", 0.999))).to(device)
    flow_matcher = OptimalTransportFlowMatching(
        mask_ratio=mask_ratio,
        mask_mode=cfg["ssfm"].get("mask_mode", "spatial"),
        stratified_time=bool(cfg["ssfm"].get("stratified_time", True)),
        eps=float(cfg["ssfm"].get("eps", 1e-6)),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
        betas=tuple(float(b) for b in train_cfg.get("betas", [0.9, 0.999])),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    start_epoch = 1
    global_step = 0
    best_loss = float("inf")

    if args.resume:
        resume_ckpt = find_latest_checkpoint(ckpt_dir)
        if resume_ckpt is not None:
            logger.info("Resuming training from Google Drive checkpoint: %s", resume_ckpt)
            state = torch.load(resume_ckpt, map_location=device, weights_only=False)
            model.load_state_dict(state["model"])
            ema.load_state_dict(state["ema"])
            optimizer.load_state_dict(state["optimizer"])
            if "scaler" in state and use_grad_scaler:
                scaler.load_state_dict(state["scaler"])
            start_epoch = int(state["epoch"]) + 1
            global_step = int(state.get("global_step", 0))
            best_loss = float(state.get("best_loss", float("inf")))
            logger.info("Resumed at epoch %d (global_step=%d, best_loss=%.6f)", start_epoch, global_step, best_loss)
        else:
            logger.info("--resume passed but no existing checkpoint in %s; starting fresh.", ckpt_dir)

    vae_codec: Optional[VAELatentCodec] = None
    if not args.no_vae_decode:
        try:
            vae_codec = VAELatentCodec.from_pretrained(
                model_id=cfg["vae"]["model_id"],
                device=device,
                cache_dir=paths["hf_cache_dir"],
                scaling_factor=float(cfg["vae"]["scaling_factor"]),
                amp_dtype=train_cfg.get("amp_dtype", "bfloat16"),
            )
        except Exception as exc:
            logger.warning("Could not load SD VAE for sample preview decoding (%s); will save latent previews.", exc)
            vae_codec = None

    num_params = sum(p.numel() for p in model.parameters())
    logger.info(
        "Starting SSFM training | exp=%s | params=%.2fM | samples=%d | mask_ratio=%.2f | epochs=%d..%d | device=%s | amp=%s (%s)",
        exp_name,
        num_params / 1e6,
        len(dataset),
        mask_ratio,
        start_epoch,
        total_epochs,
        device,
        amp_enabled,
        amp_dtype,
    )

    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    last_metrics: Dict[str, Any] = {"exp_name": exp_name, "epochs_trained": 0, "best_loss": best_loss}

    for epoch in range(start_epoch, total_epochs + 1):
        model.train()
        t_start = time.perf_counter()
        running_loss = 0.0
        running_full_mse = 0.0
        running_unmasked = 0.0
        num_batches = 0

        pbar = tqdm(loader, desc=f"[{exp_name}] Epoch {epoch}/{total_epochs}", leave=False)
        for latents, labels in pbar:
            latents = latents.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=amp_enabled,
            ):
                loss, step_metrics = flow_matcher.training_losses(model, latents, labels)

            if use_grad_scaler:
                scaler.scale(loss).backward()
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            ema.update(model)
            global_step += 1
            num_batches += 1
            running_loss += step_metrics["loss"]
            running_full_mse += step_metrics["full_mse"]
            running_unmasked += step_metrics["unmasked_fraction"]
            pbar.set_postfix(loss=f"{step_metrics['loss']:.4f}", full_mse=f"{step_metrics['full_mse']:.4f}")

        epoch_time = time.perf_counter() - t_start
        avg_loss = running_loss / max(1, num_batches)
        avg_full_mse = running_full_mse / max(1, num_batches)
        avg_unmasked = running_unmasked / max(1, num_batches)
        gpu_mem_mb = (
            float(torch.cuda.max_memory_allocated(device) / (1024**2))
            if device.type == "cuda"
            else 0.0
        )

        record = {
            "epoch": epoch,
            "global_step": global_step,
            "loss": avg_loss,
            "full_mse": avg_full_mse,
            "unmasked_fraction": avg_unmasked,
            "mask_ratio": mask_ratio,
            "lr": optimizer.param_groups[0]["lr"],
            "epoch_time_sec": round(epoch_time, 3),
            "gpu_mem_mb": round(gpu_mem_mb, 1),
        }
        with log_file.open("a", encoding="utf-8") as lf:
            lf.write(json.dumps(record) + "\n")

        logger.info(
            "Epoch %04d/%04d | loss=%.5f | full_mse=%.5f | kept=%.3f | time=%.1fs | gpu=%.0fMB",
            epoch,
            total_epochs,
            avg_loss,
            avg_full_mse,
            avg_unmasked,
            epoch_time,
            gpu_mem_mb,
        )

        is_best = avg_loss < best_loss
        if is_best:
            best_loss = avg_loss

        ckpt_payload = {
            "epoch": epoch,
            "global_step": global_step,
            "best_loss": best_loss,
            "mask_ratio": mask_ratio,
            "exp_name": exp_name,
            "config": cfg,
            "model": model.state_dict(),
            "ema": ema.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict() if use_grad_scaler else None,
        }

        # Always keep latest.pt updated on Google Drive for seamless Colab auto-resume
        atomic_torch_save(ckpt_payload, ckpt_dir / "latest.pt")
        if is_best:
            atomic_torch_save(ckpt_payload, ckpt_dir / "best.pt")
        if epoch % save_every == 0 or epoch == total_epochs:
            atomic_torch_save(ckpt_payload, ckpt_dir / f"epoch_{epoch:04d}.pt")
            logger.info("Saved checkpoint to Drive: %s", ckpt_dir / f"epoch_{epoch:04d}.pt")

        if epoch % sample_every == 0 or epoch == total_epochs:
            generate_and_save_grid(
                ema_model=ema.ema_model,
                flow_matcher=flow_matcher,
                cfg=cfg,
                device=device,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
                sample_dir=sample_dir,
                epoch=epoch,
                nfe=sample_nfe,
                vae_codec=vae_codec,
            )

        last_metrics = {
            "exp_name": exp_name,
            "final_epoch": epoch,
            "global_step": global_step,
            "final_loss": avg_loss,
            "best_loss": best_loss,
            "ckpt_dir": str(ckpt_dir),
            "sample_dir": str(sample_dir),
            "log_file": str(log_file),
        }

    return last_metrics


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    summary = train_ssfm(args)
    logger.info("Training complete: %s", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
