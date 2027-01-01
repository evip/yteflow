#!/usr/bin/env python3
"""Auto-populate Manuscript Version 01 tables directly from Google Drive evaluation outputs.

Reads:
  - <drive_root>/outputs/evaluation_summary.csv
  - <drive_root>/outputs/dataset_manifest.json (optional)
Updates the structured table blocks in `paper/manuscript_v01.md` and saves a
rendered copy onto Google Drive at `<drive_root>/outputs/manuscript_v01_filled.md`.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any, List, Optional

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.drive_paths import load_config, setup_drive_workspace

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("fill_manuscript")


def _fmt(val: Any, decimals: int = 4) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "—"
    if isinstance(val, (int, float)):
        return f"{val:.{decimals}f}"
    return str(val)


def _replace_block(text: str, start_marker: str, end_marker: str, body: str) -> str:
    pattern = re.compile(
        rf"({re.escape(start_marker)}\n).*?(\n{re.escape(end_marker)})",
        flags=re.DOTALL,
    )
    if not pattern.search(text):
        raise ValueError(f"Markers {start_marker} .. {end_marker} not found in manuscript.")
    return pattern.sub(lambda m: f"{m.group(1)}{body}{m.group(2)}", text, count=1)


def build_ablation_table(df: pd.DataFrame) -> str:
    """Build Table 1 (one row per mask_ratio, picking the median/default NFE or highest NFE)."""
    work = df.copy()
    work["mask_ratio"] = work["mask_ratio"].astype(float)
    # Prefer NFE=20 if available for each mask_ratio, else take max NFE per exp_name
    rows: List[pd.Series] = []
    for _, grp in work.groupby("mask_ratio", sort=True):
        nfe20 = grp[grp["requested_nfe"] == 20]
        chosen = nfe20.iloc[-1] if len(nfe20) > 0 else grp.sort_values("requested_nfe").iloc[-1]
        rows.append(chosen)

    header = (
        "| Experiment | Mask Ratio ($\\eta$) | Solver / NFE | FID ($\\downarrow$) | "
        "$\\text{FD}_{\\text{DINOv2}}$ ($\\downarrow$) | Mean NNDR ($\\uparrow$) | "
        "MemRate @ $\\tau=0.50$ ($\\downarrow$, %) | MemRate @ $\\tau=0.60$ ($\\downarrow$, %) | "
        "$\\text{pAUC}_{\\text{Real}}$ | $\\text{pAUC}_{\\text{Real+SSFM}}$ ($\\uparrow$) | $\\Delta\\text{pAUC}$ |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    )
    lines = [header]
    for r in rows:
        solver_nfe = f"{str(r.get('solver', 'rk4')).upper()} / {int(r.get('requested_nfe', 0))}"
        lines.append(
            f"| `{r['exp_name']}` | {_fmt(r['mask_ratio'], 2)} | {solver_nfe} | "
            f"{_fmt(r.get('fid'), 2)} | {_fmt(r.get('fd_dinov2'), 4)} | {_fmt(r.get('mean_nndr'), 4)} | "
            f"{_fmt(r.get('memorization_rate_pct_tau_0.50'), 2)} | {_fmt(r.get('memorization_rate_pct_tau_0.60'), 2)} | "
            f"{_fmt(r.get('pauc_real_only'), 4)} | {_fmt(r.get('pauc_real_plus_ssfm'), 4)} | "
            f"{_fmt(r.get('pauc_delta'), 4)} |"
        )
    return "\n".join(lines)


def build_nfe_table(df: pd.DataFrame) -> str:
    """Build Table 2 across all (exp_name, requested_nfe) evaluation rows."""
    work = df.sort_values(["mask_ratio", "requested_nfe"]).reset_index(drop=True)
    header = (
        "| Experiment | Mask Ratio ($\\eta$) | Solver | Requested NFE | Actual NFE | "
        "FID ($\\downarrow$) | Mean NNDR ($\\uparrow$) | MemRate @ $\\tau=0.50$ (%) | $\\text{pAUC}_{\\text{Real+SSFM}}$ |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    )
    lines = [header]
    for _, r in work.iterrows():
        lines.append(
            f"| `{r['exp_name']}` | {_fmt(r['mask_ratio'], 2)} | {str(r.get('solver', 'rk4')).upper()} | "
            f"{int(r.get('requested_nfe', 0))} | {int(r.get('actual_nfe', 0))} | "
            f"{_fmt(r.get('fid'), 2)} | {_fmt(r.get('mean_nndr'), 4)} | "
            f"{_fmt(r.get('memorization_rate_pct_tau_0.50'), 2)} | {_fmt(r.get('pauc_real_plus_ssfm'), 4)} |"
        )
    return "\n".join(lines)


def build_dataset_stats_block(manifest_path: Path) -> Optional[str]:
    if not manifest_path.exists():
        return None
    stats = json.loads(manifest_path.read_text(encoding="utf-8"))
    pos = int(stats.get("positive_malignant", 0))
    total = int(stats.get("metadata_rows", 0))
    pct = (100.0 * pos / total) if total > 0 else 0.0
    return (
        f"The verified ISIC 2024 cohort on Google Drive comprises **{total:,}** lesion crops "
        f"across **{int(stats.get('unique_patients', 0)):,}** unique patients "
        f"(**{pos:,}** malignant [{pct:.3f}%], **{int(stats.get('negative_benign', 0)):,}** benign; "
        f"**{int(stats.get('hdf5_images', 0)):,}** HDF5 image entries)."
    )


def fill_manuscript(
    manuscript_path: Path,
    eval_csv: Path,
    output_path: Path,
    manifest_path: Optional[Path] = None,
    update_in_place: bool = False,
) -> Path:
    if not eval_csv.exists():
        raise FileNotFoundError(
            f"Evaluation CSV not found at {eval_csv}. Run scripts/evaluate.py on Colab GPU first."
        )
    df = pd.read_csv(eval_csv)
    if df.empty:
        raise ValueError(f"Evaluation CSV {eval_csv} has zero rows.")

    text = manuscript_path.read_text(encoding="utf-8")
    text = text.replace(
        "(Pre-Execution Draft — Experimental Tables Pending Colab Pro GPU Run)",
        "(Populated with Experimental Results from Google Drive)",
    )
    text = _replace_block(
        text,
        "<!-- TABLE_ABLATION_START -->",
        "<!-- TABLE_ABLATION_END -->",
        build_ablation_table(df),
    )
    text = _replace_block(
        text,
        "<!-- TABLE_NFE_START -->",
        "<!-- TABLE_NFE_END -->",
        build_nfe_table(df),
    )

    if manifest_path is not None:
        ds_block = build_dataset_stats_block(manifest_path)
        if ds_block:
            text = _replace_block(
                text,
                "<!-- DATASET_STATS_START -->",
                "<!-- DATASET_STATS_END -->",
                ds_block,
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")
    logger.info("Wrote populated Manuscript v01 to: %s", output_path)

    if update_in_place and output_path.resolve() != manuscript_path.resolve():
        manuscript_path.write_text(text, encoding="utf-8")
        logger.info("Updated repository manuscript in place: %s", manuscript_path)

    return output_path


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Populate paper/manuscript_v01.md tables from Google Drive evaluation_summary.csv."
    )
    parser.add_argument("--config", type=str, default="configs/ssfm_isic2024.yaml")
    parser.add_argument("--drive-root", type=str, default=None)
    parser.add_argument("--manuscript", type=str, default="paper/manuscript_v01.md")
    parser.add_argument("--eval-csv", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--in-place", action="store_true", help="Also overwrite paper/manuscript_v01.md.")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    cfg = load_config(args.config, drive_root_override=args.drive_root)
    paths = setup_drive_workspace(cfg, create_dirs=True, configure_env_caches=False)

    eval_csv = Path(args.eval_csv) if args.eval_csv else (paths["outputs_dir"] / "evaluation_summary.csv")
    output_path = Path(args.output) if args.output else (paths["outputs_dir"] / "manuscript_v01_filled.md")
    manifest_path = paths["outputs_dir"] / "dataset_manifest.json"

    fill_manuscript(
        manuscript_path=Path(args.manuscript),
        eval_csv=eval_csv,
        output_path=output_path,
        manifest_path=manifest_path,
        update_in_place=args.in_place,
    )


if __name__ == "__main__":
    main()
