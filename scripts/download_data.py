#!/usr/bin/env python3
"""Download ISIC 2024 dataset from Kaggle directly to Google Drive (yteflow).

Workflow:
1. Reads Kaggle credentials from Google Drive:
   - /content/drive/MyDrive/yteflow/keys/kaggle.json (primary)
   - /content/drive/MyDrive/keys/kaggle.json (fallback)
   - or --kaggle-json / KAGGLE_USERNAME + KAGGLE_KEY env vars.
2. Downloads `train-image.hdf5` and `train-metadata.csv` from `isic-2024-challenge`
   staging temporary archives inside `<drive_root>/tmp/kaggle/` (on Google Drive,
   NOT ephemeral Colab local disk).
3. Verifies extracted files and moves them atomically into `<drive_root>/raw/`.
4. Optionally generates leak-free patient-level splits in `<drive_root>/splits/`.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

import h5py
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.isic_dataset import create_patient_level_splits
from src.utils.drive_paths import find_existing_path, load_config, setup_drive_workspace

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("download_data")

TARGET_FILES = ("train-metadata.csv", "train-image.hdf5")


def load_kaggle_credentials(
    kaggle_json_override: Optional[str],
    candidate_paths: List[str],
) -> Dict[str, str]:
    """Load Kaggle credentials from Drive kaggle.json or environment (legacy key or API token)."""
    if os.environ.get("KAGGLE_API_TOKEN"):
        logger.info("Using KAGGLE_API_TOKEN from environment variables.")
        return {"KAGGLE_API_TOKEN": os.environ["KAGGLE_API_TOKEN"]}

    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        logger.info("Using Kaggle credentials from environment variables.")
        return {
            "KAGGLE_USERNAME": os.environ["KAGGLE_USERNAME"],
            "KAGGLE_KEY": os.environ["KAGGLE_KEY"],
        }

    search_list: List[str] = []
    if kaggle_json_override:
        search_list.append(kaggle_json_override)
    search_list.extend(candidate_paths)
    search_list.append(str(Path.home() / ".kaggle" / "kaggle.json"))

    key_path = find_existing_path(search_list)
    if key_path is None:
        raise FileNotFoundError(
            "kaggle.json not found. Upload your Kaggle API token to "
            "/content/drive/MyDrive/yteflow/keys/kaggle.json (or /content/drive/MyDrive/keys/kaggle.json) "
            "or pass --kaggle-json <path>."
        )

    logger.info("Loading Kaggle credentials from: %s", key_path)
    with key_path.open("r", encoding="utf-8") as f:
        creds = json.load(f)

    if "token" in creds:
        return {"KAGGLE_API_TOKEN": str(creds["token"])}
    if "username" not in creds or "key" not in creds:
        raise ValueError(
            f"Invalid kaggle.json format in {key_path}: expected 'username'+'key' or 'token'."
        )

    return {
        "KAGGLE_USERNAME": str(creds["username"]),
        "KAGGLE_KEY": str(creds["key"]),
    }


def _extract_if_zipped(downloaded_path: Path, extract_dir: Path, expected_name: str) -> Path:
    """Extract a Kaggle .zip archive inside Google Drive tmp dir if needed."""
    if downloaded_path.suffix == ".zip" or zipfile.is_zipfile(downloaded_path):
        logger.info("Extracting archive %s inside Drive tmp directory...", downloaded_path.name)
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(downloaded_path, "r") as zf:
            zf.extractall(extract_dir)
        extracted = extract_dir / expected_name
        if not extracted.exists():
            matches = list(extract_dir.rglob(expected_name))
            if not matches:
                raise FileNotFoundError(
                    f"Expected {expected_name} inside {downloaded_path}, found: {list(extract_dir.iterdir())}"
                )
            extracted = matches[0]
        return extracted
    return downloaded_path


def download_competition_file(
    competition: str,
    filename: str,
    raw_dir: Path,
    tmp_kaggle_dir: Path,
    env: Dict[str, str],
    force: bool = False,
    keep_tmp_zips: bool = False,
) -> Path:
    """Download a single competition file into Drive tmp and move into Drive raw_dir."""
    target_path = raw_dir / filename
    if target_path.exists() and target_path.stat().st_size > 0 and not force:
        logger.info("Already exists on Google Drive, skipping: %s", target_path)
        return target_path

    tmp_kaggle_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "kaggle",
        "competitions",
        "download",
        "-c",
        competition,
        "-f",
        filename,
        "-p",
        str(tmp_kaggle_dir),
    ]
    if force:
        cmd.append("--force")

    logger.info("Running Kaggle CLI: %s", " ".join(cmd))
    try:
        subprocess.run(cmd, env=env, check=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"Kaggle download failed for '{filename}' (exit {exc.returncode}). "
            f"If you see HTTP 403 Forbidden, open https://www.kaggle.com/competitions/{competition}/rules "
            "while signed into your Kaggle account and click 'I Understand and Accept', then re-run."
        ) from exc

    zip_candidate = tmp_kaggle_dir / f"{filename}.zip"
    plain_candidate = tmp_kaggle_dir / filename
    if zip_candidate.exists():
        downloaded = zip_candidate
    elif plain_candidate.exists():
        downloaded = plain_candidate
    else:
        raise FileNotFoundError(
            f"Download finished but neither {zip_candidate} nor {plain_candidate} was found."
        )

    extract_dir = tmp_kaggle_dir / f"extract_{filename.replace('.', '_')}"
    extracted = _extract_if_zipped(downloaded, extract_dir, filename)

    raw_dir.mkdir(parents=True, exist_ok=True)
    tmp_dest = raw_dir / f".{filename}.staging"
    shutil.move(str(extracted), str(tmp_dest))
    os.replace(tmp_dest, target_path)
    logger.info("Saved verified file to Google Drive: %s (%.2f MB)", target_path, target_path.stat().st_size / 1e6)

    if extract_dir.exists():
        shutil.rmtree(extract_dir, ignore_errors=True)
    if not keep_tmp_zips and downloaded.exists() and downloaded != target_path:
        downloaded.unlink(missing_ok=True)

    return target_path


def verify_isic_raw_files(raw_dir: Path, hdf5_filename: str, metadata_filename: str) -> Dict[str, int]:
    """Validate downloaded ISIC 2024 HDF5 and metadata CSV on Google Drive."""
    meta_path = raw_dir / metadata_filename
    hdf5_path = raw_dir / hdf5_filename
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing metadata CSV: {meta_path}")
    if not hdf5_path.exists():
        raise FileNotFoundError(f"Missing HDF5 images file: {hdf5_path}")

    df = pd.read_csv(meta_path, low_memory=False)
    for col in ("isic_id", "target", "patient_id"):
        if col not in df.columns:
            raise ValueError(f"Metadata CSV {meta_path} missing required column '{col}'.")

    with h5py.File(hdf5_path, "r", locking=False) as hf:
        num_h5_keys = len(hf.keys())

    stats = {
        "metadata_rows": int(len(df)),
        "positive_malignant": int((df["target"] == 1).sum()),
        "negative_benign": int((df["target"] == 0).sum()),
        "unique_patients": int(df["patient_id"].nunique(dropna=True)),
        "hdf5_images": int(num_h5_keys),
    }
    logger.info("ISIC 2024 verification summary on Google Drive: %s", stats)
    return stats


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download ISIC 2024 files from Kaggle to Google Drive (yteflow)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/ssfm_isic2024.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--drive-root",
        type=str,
        default=None,
        help="Override Google Drive base folder (default: /content/drive/MyDrive/yteflow).",
    )
    parser.add_argument(
        "--kaggle-json",
        type=str,
        default=None,
        help="Explicit path to kaggle.json on Google Drive.",
    )
    parser.add_argument(
        "--files",
        nargs="+",
        default=list(TARGET_FILES),
        help="Competition files to download (default: train-metadata.csv train-image.hdf5).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if files already exist on Google Drive.",
    )
    parser.add_argument(
        "--keep-tmp-zips",
        action="store_true",
        help="Keep downloaded zip archives inside <drive_root>/tmp/kaggle/ after extraction.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Skip download and only verify existing raw files on Google Drive.",
    )
    parser.add_argument(
        "--skip-splits",
        action="store_true",
        help="Do not automatically generate patient-level splits after downloading.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    cfg = load_config(args.config, drive_root_override=args.drive_root)
    paths = setup_drive_workspace(cfg, create_dirs=True, configure_env_caches=True)

    data_cfg = cfg["data"]
    competition = data_cfg["competition"]
    hdf5_filename = data_cfg["hdf5_filename"]
    metadata_filename = data_cfg["metadata_filename"]

    if not args.verify_only:
        creds = load_kaggle_credentials(
            kaggle_json_override=args.kaggle_json,
            candidate_paths=cfg["paths"].get("kaggle_key_candidates", []),
        )
        run_env = os.environ.copy()
        run_env.update(creds)
        run_env["TMPDIR"] = str(paths["tmp_dir"])

        for fname in args.files:
            download_competition_file(
                competition=competition,
                filename=fname,
                raw_dir=paths["raw_dir"],
                tmp_kaggle_dir=paths["kaggle_tmp_dir"],
                env=run_env,
                force=args.force,
                keep_tmp_zips=args.keep_tmp_zips,
            )

    stats = verify_isic_raw_files(paths["raw_dir"], hdf5_filename, metadata_filename)
    manifest_path = paths["outputs_dir"] / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    logger.info("Wrote dataset manifest to Google Drive: %s", manifest_path)

    if not args.skip_splits:
        splits_path = paths["splits_dir"] / data_cfg["splits_filename"]
        create_patient_level_splits(
            metadata_csv=paths["raw_dir"] / metadata_filename,
            output_csv=splits_path,
            n_splits=int(data_cfg["n_splits"]),
            val_fold=int(data_cfg["val_fold"]),
            test_fold=int(data_cfg["test_fold"]),
            seed=int(cfg["experiment"]["seed"]),
        )


if __name__ == "__main__":
    main()
