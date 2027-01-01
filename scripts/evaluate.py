#!/usr/bin/env python3
"""Master evaluation script for SSFM on ISIC 2024: FID, DINOv2 NNDR, and Clinical pAUC.

Aggregates results across experiments / mask ratios (eta) and NFE settings and
writes consolidated `.csv` and detailed `.json` reports onto Google Drive under
`/content/drive/MyDrive/yteflow/outputs/`.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import linalg
from torch.utils.data import DataLoader
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train import make_experiment_name
from src.data.isic_dataset import (
    ISIC2024Dataset,
    build_image_transform,
    create_patient_level_splits,
    select_generative_subset,
)
from src.metrics.clinical_eval import run_clinical_augmentation_comparison
from src.metrics.memorization import (
    DINOv2FeatureExtractor,
    ImagePathDataset,
    compute_nndr_metrics,
    load_or_extract_features,
)
from src.utils.drive_paths import (
    load_config,
    seed_everything,
    select_device,
    setup_drive_workspace,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("evaluate")


def compute_frechet_distance_from_features(
    real_features: torch.Tensor,
    gen_features: torch.Tensor,
    eps: float = 1e-6,
) -> float:
    """Compute Gaussian Fréchet Distance between two feature sets (fallback / FD metric)."""
    r = real_features.float().cpu().numpy()
    g = gen_features.float().cpu().numpy()
    if len(r) < 2 or len(g) < 2:
        return float("nan")

    mu1, sigma1 = np.mean(r, axis=0), np.cov(r, rowvar=False)
    mu2, sigma2 = np.mean(g, axis=0), np.cov(g, rowvar=False)
    diff = mu1 - mu2

    covmean = linalg.sqrtm(sigma1 @ sigma2)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset) @ (sigma2 + offset))
    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fd = float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2.0 * np.trace(covmean))
    return max(0.0, fd)


@torch.inference_mode()
def compute_fid_score(
    real_dataset: ISIC2024Dataset,
    gen_image_paths: Sequence[str | Path],
    device: torch.device,
    batch_size: int = 64,
    num_workers: int = 2,
) -> float:
    """Compute standard Inception-v3 FID via torchmetrics on GPU."""
    from torchmetrics.image.fid import FrechetInceptionDistance

    fid = FrechetInceptionDistance(feature=2048, normalize=True).to(device)
    eff_workers = num_workers if device.type == "cuda" else 0
    pin = device.type == "cuda"

    real_loader = DataLoader(
        real_dataset,
        batch_size=min(batch_size, max(1, len(real_dataset))),
        shuffle=False,
        num_workers=eff_workers,
        pin_memory=pin,
    )
    for batch in tqdm(real_loader, desc="FID (real images)", leave=False):
        fid.update(batch["image"].to(device, non_blocking=True), real=True)

    gen_ds = ImagePathDataset(gen_image_paths, image_size=299)
    gen_ds.transform = build_image_transform(image_size=299, normalize_mode="zero_one", is_train=False)
    gen_loader = DataLoader(
        gen_ds,
        batch_size=min(batch_size, max(1, len(gen_ds))),
        shuffle=False,
        num_workers=eff_workers,
        pin_memory=pin,
    )
    for batch in tqdm(gen_loader, desc="FID (generated images)", leave=False):
        fid.update(batch["image"].to(device, non_blocking=True), real=False)

    return float(fid.compute().item())


def discover_generated_runs(
    generated_dir: Path,
    exp_name: str,
    requested_nfes: Optional[List[int]] = None,
) -> List[Path]:
    """Find `nfe_*` manifest files generated for an experiment on Google Drive."""
    exp_dir = generated_dir / exp_name
    if not exp_dir.exists():
        raise FileNotFoundError(
            f"Generated output directory not found: {exp_dir}. Run scripts/sample.py first."
        )

    manifests: List[Path] = []
    if requested_nfes:
        for nfe in requested_nfes:
            m = exp_dir / f"nfe_{nfe}" / "manifest.json"
            if m.exists():
                manifests.append(m)
            else:
                logger.warning("Expected manifest not found for NFE=%d: %s", nfe, m)
    else:
        for nfe_dir in sorted(exp_dir.glob("nfe_*")):
            m = nfe_dir / "manifest.json"
            if m.exists():
                manifests.append(m)

    if not manifests:
        raise FileNotFoundError(f"No manifest.json files found under {exp_dir}.")
    return manifests


def upsert_summary_csv(csv_path: Path, new_rows: List[Dict[str, Any]]) -> pd.DataFrame:
    """Append or update rows in evaluation_summary.csv keyed by (exp_name, requested_nfe)."""
    new_df = pd.DataFrame(new_rows)
    if csv_path.exists() and csv_path.stat().st_size > 0:
        old_df = pd.read_csv(csv_path)
        combined = pd.concat([old_df, new_df], ignore_index=True)
        combined = combined.drop_duplicates(
            subset=["exp_name", "requested_nfe"],
            keep="last",
        ).reset_index(drop=True)
    else:
        combined = new_df

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = csv_path.with_suffix(".csv.tmp")
    combined.to_csv(tmp_csv, index=False)
    tmp_csv.replace(csv_path)
    return combined


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate SSFM experiments on ISIC 2024 (FID, DINOv2 NNDR, Clinical pAUC)."
    )
    parser.add_argument("--config", type=str, default="configs/ssfm_isic2024.yaml")
    parser.add_argument("--drive-root", type=str, default=None)
    parser.add_argument("--exp-name", type=str, default=None, help="Single experiment name.")
    parser.add_argument(
        "--mask-ratios",
        type=float,
        nargs="+",
        default=None,
        help="Evaluate multiple ablation mask ratios eta (e.g. 0.0 0.5 0.85 0.95 0.98).",
    )
    parser.add_argument("--mask-ratio", type=float, default=None, help="Single mask ratio eta.")
    parser.add_argument("--nfe", type=int, nargs="+", default=None, help="Specific NFE folder(s) to evaluate.")
    parser.add_argument("--skip-fid", action="store_true", help="Skip Inception-v3 FID (still reports DINOv2 FD).")
    parser.add_argument("--skip-clinical", action="store_true", help="Skip downstream clinical classifier eval.")
    parser.add_argument("--debug", action="store_true", help="Fast debug evaluation on small subsets.")
    parser.add_argument("--require-gpu", action="store_true", help="Fail if CUDA GPU is unavailable.")
    return parser.parse_args(argv)


def run_evaluation(
    args: argparse.Namespace,
    dinov2_extractor: Optional[DINOv2FeatureExtractor] = None,
    clinical_model_factory: Optional[Callable[[], nn.Module]] = None,
) -> pd.DataFrame:
    cfg = load_config(args.config, drive_root_override=args.drive_root)
    paths = setup_drive_workspace(cfg, create_dirs=True, configure_env_caches=True)
    seed_everything(int(cfg["experiment"]["seed"]))

    require_gpu = args.require_gpu or bool(cfg["experiment"].get("require_gpu", False))
    device = select_device(cfg["experiment"].get("device", "cuda"), require_gpu=require_gpu)

    data_cfg = cfg["data"]
    eval_cfg = cfg["evaluation"]
    mem_cfg = eval_cfg["memorization"]
    clin_cfg = eval_cfg["clinical"]

    hdf5_path = paths["raw_dir"] / data_cfg["hdf5_filename"]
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

    # Determine list of experiments to evaluate
    exp_names: List[str] = []
    if args.exp_name:
        exp_names.append(args.exp_name)
    elif args.mask_ratios:
        for eta in args.mask_ratios:
            exp_names.append(make_experiment_name(cfg, float(eta), None, debug=args.debug))
    else:
        eta = float(args.mask_ratio) if args.mask_ratio is not None else float(cfg["ssfm"]["mask_ratio"])
        exp_names.append(make_experiment_name(cfg, eta, None, debug=args.debug))

    # Build real training subset used for DINOv2 anti-memorization reference & FID
    max_ref_samples = int(cfg["debug"]["max_samples"]) if args.debug else None
    real_ref_df = select_generative_subset(
        splits_df,
        split="train",
        subset_mode=data_cfg["generative_subset"],
        neg_to_pos_ratio=int(data_cfg["neg_to_pos_ratio"]),
        max_samples=max_ref_samples,
        seed=int(cfg["experiment"]["seed"]),
    )

    real_dino_ds = ISIC2024Dataset(
        metadata_df=real_ref_df,
        hdf5_path=hdf5_path,
        transform=build_image_transform(
            image_size=int(mem_cfg["image_size"]),
            normalize_mode="imagenet",
            is_train=False,
        ),
    )

    extractor = dinov2_extractor or DINOv2FeatureExtractor.from_pretrained(
        backbone=mem_cfg["backbone"],
        device=device,
        amp_dtype=cfg["train"].get("amp_dtype", "bfloat16"),
    )
    dino_cache_name = "dinov2_train_features_debug.pt" if args.debug else "dinov2_train_features.pt"
    train_dino_feats, train_dino_ids = load_or_extract_features(
        dataset=real_dino_ds,
        extractor=extractor,
        cache_path=paths["cache_dir"] / dino_cache_name,
        batch_size=int(mem_cfg["batch_size"]),
        num_workers=int(data_cfg["num_workers"]),
        desc="DINOv2 (real train reference)",
    )

    real_fid_ds = ISIC2024Dataset(
        metadata_df=real_ref_df,
        hdf5_path=hdf5_path,
        transform=build_image_transform(image_size=299, normalize_mode="zero_one", is_train=False),
    )

    cached_real_only_clinical: Optional[Dict[str, Any]] = None
    summary_rows: List[Dict[str, Any]] = []

    for exp_name in exp_names:
        manifest_paths = discover_generated_runs(paths["generated_dir"], exp_name, args.nfe)
        for manifest_path in manifest_paths:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            gen_paths = [Path(item["path"]) for item in manifest["images"]]
            malignant_gen_paths = [
                Path(item["path"]) for item in manifest["images"] if int(item["label"]) == 1
            ] or gen_paths

            req_nfe = int(manifest["requested_nfe"])
            mask_ratio = float(manifest.get("mask_ratio", cfg["ssfm"]["mask_ratio"]))
            logger.info(
                "Evaluating exp=%s | eta=%.2f | NFE=%d (%d generated images)",
                exp_name,
                mask_ratio,
                req_nfe,
                len(gen_paths),
            )

            # 1) DINOv2 Anti-Memorization (NNDR) + DINOv2 Fréchet Distance
            gen_dino_ds = ImagePathDataset(gen_paths, image_size=int(mem_cfg["image_size"]))
            gen_dino_feats, _ = extractor.extract_dataset(
                dataset=gen_dino_ds,
                batch_size=int(mem_cfg["batch_size"]),
                num_workers=int(data_cfg["num_workers"]),
                desc=f"DINOv2 ({exp_name} NFE={req_nfe})",
            )
            mem_res = compute_nndr_metrics(
                train_features=train_dino_feats,
                gen_features=gen_dino_feats,
                thresholds=mem_cfg["nndr_thresholds"],
                distance_metric=mem_cfg.get("distance_metric", "cosine"),
                device=device,
                train_ids=train_dino_ids,
            )
            fd_dinov2 = compute_frechet_distance_from_features(train_dino_feats, gen_dino_feats)

            # 2) Inception-v3 FID
            fid_val = float("nan")
            if not args.skip_fid and bool(eval_cfg.get("fid_enabled", True)):
                try:
                    fid_val = compute_fid_score(
                        real_dataset=real_fid_ds,
                        gen_image_paths=gen_paths,
                        device=device,
                        batch_size=int(mem_cfg["batch_size"]),
                        num_workers=int(data_cfg["num_workers"]),
                    )
                except Exception as exc:
                    logger.warning("Inception FID failed (%s); falling back to DINOv2 Fréchet Distance.", exc)
                    fid_val = fd_dinov2

            # 3) Clinical Downstream pAUC (>=80% TPR)
            clin_res: Optional[Dict[str, Any]] = None
            if not args.skip_clinical:
                synth_cap = int(clin_cfg.get("synthetic_malignant_samples", 400))
                if args.debug:
                    synth_cap = min(synth_cap, len(malignant_gen_paths))
                clin_res = run_clinical_augmentation_comparison(
                    splits_df=splits_df,
                    hdf5_path=hdf5_path,
                    synthetic_image_paths=malignant_gen_paths[:synth_cap],
                    device=device,
                    backbone=str(clin_cfg["backbone"]),
                    pretrained=(False if clinical_model_factory is not None else bool(clin_cfg.get("pretrained", True))),
                    image_size=int(clin_cfg["image_size"]),
                    epochs=2 if args.debug else int(clin_cfg["epochs"]),
                    batch_size=8 if args.debug else int(clin_cfg["batch_size"]),
                    lr=float(clin_cfg["lr"]),
                    weight_decay=float(clin_cfg["weight_decay"]),
                    amp_dtype=cfg["train"].get("amp_dtype", "bfloat16"),
                    min_tpr=float(clin_cfg.get("pauc_min_tpr", 0.80)),
                    max_neg_train=40 if args.debug else int(clin_cfg.get("max_neg_train", 4000)),
                    max_eval_samples=40 if args.debug else None,
                    num_workers=int(data_cfg["num_workers"]),
                    seed=int(cfg["experiment"]["seed"]),
                    ckpt_dir=paths["checkpoints_dir"] / "clinical" / f"{exp_name}_nfe{req_nfe}",
                    cached_real_only_result=cached_real_only_clinical,
                    model_factory=clinical_model_factory,
                )
                cached_real_only_clinical = clin_res["real_only"]

            row: Dict[str, Any] = {
                "exp_name": exp_name,
                "mask_ratio": mask_ratio,
                "solver": manifest.get("solver", "rk4"),
                "requested_nfe": req_nfe,
                "actual_nfe": int(manifest.get("actual_nfe", req_nfe)),
                "num_generated": len(gen_paths),
                "fid": round(fid_val, 4) if np.isfinite(fid_val) else None,
                "fd_dinov2": round(fd_dinov2, 4) if np.isfinite(fd_dinov2) else None,
                "mean_nndr": round(mem_res["mean_nndr"], 5),
                "median_nndr": round(mem_res["median_nndr"], 5),
            }
            for tau in mem_cfg["nndr_thresholds"]:
                tau_key = f"memorization_rate_pct_tau_{float(tau):.2f}"
                row[tau_key] = round(mem_res[tau_key], 3)

            if clin_res is not None:
                row.update(
                    {
                        "clinical_backbone": clin_cfg["backbone"],
                        "pauc_real_only": round(clin_res["pauc_real_only"], 5),
                        "pauc_real_plus_ssfm": round(clin_res["pauc_real_plus_ssfm"], 5),
                        "pauc_delta": round(clin_res["pauc_delta"], 5),
                        "auroc_real_only": round(clin_res["auroc_real_only"], 5),
                        "auroc_real_plus_ssfm": round(clin_res["auroc_real_plus_ssfm"], 5),
                    }
                )

            summary_rows.append(row)

            # Save detailed JSON per run onto Google Drive
            detailed = {
                "summary": row,
                "memorization": mem_res,
                "clinical": clin_res,
            }
            detail_path = paths["outputs_dir"] / f"{exp_name}_nfe{req_nfe}_eval.json"
            detail_path.write_text(json.dumps(detailed, indent=2), encoding="utf-8")
            logger.info("Saved detailed evaluation JSON to Google Drive: %s", detail_path)

    csv_path = paths["outputs_dir"] / "evaluation_summary.csv"
    summary_df = upsert_summary_csv(csv_path, summary_rows)
    logger.info("Saved master evaluation CSV to Google Drive: %s\n%s", csv_path, summary_df.to_string(index=False))
    return summary_df


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    run_evaluation(args)


if __name__ == "__main__":
    main()
