"""Unit & integration tests for DINOv2 NNDR memorization, ISIC 2024 pAUC, and evaluate.py."""

from __future__ import annotations

import io
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import roc_curve

from scripts.evaluate import parse_args, run_evaluation
from src.metrics.clinical_eval import compute_isic_pauc
from src.metrics.memorization import DINOv2FeatureExtractor, compute_nndr_metrics


def _reference_trapezoidal_pauc_above_tpr(
    y_true: np.ndarray,
    y_score: np.ndarray,
    min_tpr: float = 0.80,
) -> float:
    """Direct geometric integration of (1 - FPR) over TPR in [min_tpr, 1.0]."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    # Clip and interpolate the ROC curve at TPR == min_tpr
    if tpr[-1] < min_tpr:
        return 0.0
    t_grid = np.linspace(min_tpr, 1.0, 20000)
    # On ROC curve, FPR as a function of TPR (taking left-continuous minimum FPR for flat segments)
    # Integrate by flipping axes: area above min_tpr = integral_{min_tpr}^1 (1 - fpr(t)) dt
    # Use exact segment integration from sklearn roc_curve points:
    area = 0.0
    for i in range(len(tpr) - 1):
        t0, t1 = tpr[i], tpr[i + 1]
        f0, f1 = fpr[i], fpr[i + 1]
        if t1 <= min_tpr or t1 == t0:
            continue
        if t0 < min_tpr < t1:
            alpha = (min_tpr - t0) / (t1 - t0)
            f0 = f0 + alpha * (f1 - f0)
            t0 = min_tpr
        # Trapezoid of (1 - fpr) over [t0, t1]
        area += 0.5 * ((1.0 - f0) + (1.0 - f1)) * (t1 - t0)
    return float(area)


def test_isic_pauc_matches_exact_geometric_integral() -> None:
    rng = np.random.default_rng(42)
    y_true = np.array([0] * 180 + [1] * 20)
    y_score = rng.normal(loc=0.0, scale=1.0, size=200)
    y_score[180:] += 1.4

    pauc_fn = compute_isic_pauc(y_true, y_score, min_tpr=0.80)
    pauc_geom = _reference_trapezoidal_pauc_above_tpr(y_true, y_score, min_tpr=0.80)
    assert pauc_fn == pytest.approx(pauc_geom, abs=1e-5)

    # Perfect classifier -> exact 0.20
    perfect_scores = y_true.astype(float)
    assert compute_isic_pauc(y_true, perfect_scores, min_tpr=0.80) == pytest.approx(0.20, abs=1e-6)

    # Completely inverted classifier -> exact 0.00
    worst_scores = (1 - y_true).astype(float)
    assert compute_isic_pauc(y_true, worst_scores, min_tpr=0.80) == pytest.approx(0.0, abs=1e-6)


def test_nndr_detects_memorized_vs_novel_samples() -> None:
    torch.manual_seed(123)
    # Construct 20 well-separated unit vectors on R^64
    train_feats = torch.nn.functional.normalize(torch.randn(20, 64), p=2, dim=-1)

    # 5 memorized samples (near-duplicates of train_feats[:5]) + 5 novel midpoint/random samples
    memorized = train_feats[:5] + 0.02 * torch.randn(5, 64)
    novel = torch.nn.functional.normalize(torch.randn(5, 64), p=2, dim=-1)
    gen_feats = torch.cat([memorized, novel], dim=0)

    res_euc = compute_nndr_metrics(
        train_features=train_feats,
        gen_features=gen_feats,
        thresholds=(0.5, 0.6),
        distance_metric="euclidean",
        device=torch.device("cpu"),
        train_ids=[f"ISIC_{i:04d}" for i in range(20)],
    )
    nndr = np.array(res_euc["nndr"])
    # Memorized samples should have very small NNDR (< 0.3); novel samples near 1.0 (> 0.8)
    assert (nndr[:5] < 0.3).all()
    assert (nndr[5:] > 0.7).all()
    assert res_euc["memorization_rate_pct_tau_0.50"] == pytest.approx(50.0)
    assert res_euc["nearest_train_ids"][:5] == [f"ISIC_{i:04d}" for i in range(5)]

    res_cos = compute_nndr_metrics(
        train_features=train_feats,
        gen_features=gen_feats,
        thresholds=(0.5,),
        distance_metric="cosine",
        device=torch.device("cpu"),
    )
    assert res_cos["memorization_rate_pct_tau_0.50"] == pytest.approx(50.0)


class _TinyFeatureNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(3 * 16, 32),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _TinyBinaryClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(8, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def test_evaluate_script_end_to_end_csv_on_drive(tmp_path: Path) -> None:
    drive_root = tmp_path / "yteflow"
    raw_dir = drive_root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    hdf5_path = raw_dir / "train-image.hdf5"
    meta_path = raw_dir / "train-metadata.csv"

    # Build a 25-patient synthetic ISIC dataset (10 malignant patients -> all 5 folds have positives!)
    rng = np.random.default_rng(7)
    rows = []
    with h5py.File(hdf5_path, "w") as hf:
        idx = 0
        for p in range(25):
            pid = f"PAT_{p:04d}"
            has_mal = p < 10
            for j in range(3):
                isic_id = f"ISIC_{idx:05d}"
                target = 1 if (has_mal and j == 0) else 0
                base = 180 if target == 1 else 60
                arr = np.clip(base + rng.integers(-30, 30, size=(32, 32, 3)), 0, 255).astype(np.uint8)
                buf = io.BytesIO()
                Image.fromarray(arr).save(buf, format="JPEG")
                hf.create_dataset(isic_id, data=np.bytes_(buf.getvalue()))
                rows.append({"isic_id": isic_id, "patient_id": pid, "target": target})
                idx += 1
    pd.DataFrame(rows).to_csv(meta_path, index=False)

    # Create synthetic generated images + manifest for exp_name under Drive generated/
    exp_name = "ssfm_eta085_dit_small_debug"
    gen_dir = drive_root / "generated" / exp_name / "nfe_4"
    img_dir = gen_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    img_records = []
    for k in range(6):
        arr = np.clip(180 + rng.integers(-25, 25, size=(32, 32, 3)), 0, 255).astype(np.uint8)
        p = img_dir / f"gen_{k:05d}_cls1.png"
        Image.fromarray(arr).save(p)
        img_records.append({"filename": p.name, "path": str(p), "label": 1})

    manifest = {
        "exp_name": exp_name,
        "mask_ratio": 0.85,
        "solver": "rk4",
        "requested_nfe": 4,
        "actual_nfe": 4,
        "num_samples": len(img_records),
        "images": img_records,
    }
    (gen_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Run master evaluate.py end-to-end with offline lightweight feature extractor & classifier
    args = parse_args(
        [
            "--config",
            "configs/ssfm_isic2024.yaml",
            "--drive-root",
            str(drive_root),
            "--mask-ratio",
            "0.85",
            "--skip-fid",
            "--debug",
        ]
    )
    extractor = DINOv2FeatureExtractor(model=_TinyFeatureNet(), device=torch.device("cpu"))
    summary_df = run_evaluation(
        args,
        dinov2_extractor=extractor,
        clinical_model_factory=_TinyBinaryClassifier,
    )

    csv_path = drive_root / "outputs" / "evaluation_summary.csv"
    detail_json = drive_root / "outputs" / f"{exp_name}_nfe4_eval.json"
    assert csv_path.exists()
    assert detail_json.exists()
    assert len(summary_df) == 1
    row = summary_df.iloc[0]
    assert row["exp_name"] == exp_name
    assert row["mask_ratio"] == pytest.approx(0.85)
    assert 0.0 <= row["pauc_real_only"] <= 0.20
    assert 0.0 <= row["pauc_real_plus_ssfm"] <= 0.20
    assert "memorization_rate_pct_tau_0.50" in summary_df.columns
    assert "memorization_rate_pct_tau_0.60" in summary_df.columns
    assert (drive_root / "cache" / "dinov2_train_features_debug.pt").exists()
