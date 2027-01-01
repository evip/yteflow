"""Unit test verifying automated population of Manuscript v01 tables from evaluation CSV."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from scripts.fill_manuscript_results import fill_manuscript


def test_fill_manuscript_populates_tables_and_dataset_stats(tmp_path: Path) -> None:
    outputs_dir = tmp_path / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    eval_csv = outputs_dir / "evaluation_summary.csv"
    pd.DataFrame(
        [
            {
                "exp_name": "ssfm_eta000_dit_small",
                "mask_ratio": 0.0,
                "solver": "rk4",
                "requested_nfe": 20,
                "actual_nfe": 20,
                "fid": 24.51,
                "fd_dinov2": 0.1421,
                "mean_nndr": 0.7123,
                "memorization_rate_pct_tau_0.50": 12.4,
                "memorization_rate_pct_tau_0.60": 21.8,
                "pauc_real_only": 0.1512,
                "pauc_real_plus_ssfm": 0.1540,
                "pauc_delta": 0.0028,
            },
            {
                "exp_name": "ssfm_eta085_dit_small",
                "mask_ratio": 0.85,
                "solver": "rk4",
                "requested_nfe": 20,
                "actual_nfe": 20,
                "fid": 22.10,
                "fd_dinov2": 0.1289,
                "mean_nndr": 0.8842,
                "memorization_rate_pct_tau_0.50": 1.6,
                "memorization_rate_pct_tau_0.60": 4.2,
                "pauc_real_only": 0.1512,
                "pauc_real_plus_ssfm": 0.1635,
                "pauc_delta": 0.0123,
            },
        ]
    ).to_csv(eval_csv, index=False)

    manifest = outputs_dir / "dataset_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "metadata_rows": 401059,
                "positive_malignant": 393,
                "negative_benign": 400666,
                "unique_patients": 1042,
                "hdf5_images": 401059,
            }
        ),
        encoding="utf-8",
    )

    out_md = outputs_dir / "manuscript_v01_filled.md"
    fill_manuscript(
        manuscript_path=Path("paper/manuscript_v01.md"),
        eval_csv=eval_csv,
        output_path=out_md,
        manifest_path=manifest,
        update_in_place=False,
    )

    rendered = out_md.read_text(encoding="utf-8")
    assert "401,059" in rendered
    assert "ssfm_eta085_dit_small" in rendered
    assert "0.1635" in rendered
    assert "0.0123" in rendered
    assert "*Pending Colab Pro GPU run*" not in rendered
