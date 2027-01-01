"""Google Drive workspace management, YAML configuration, and GPU helpers.

Ensures all raw data, temporary files, model caches, checkpoints, samples, and
evaluation outputs are stored persistently on Google Drive under
`/content/drive/MyDrive/yteflow` (never on ephemeral Colab local disk).
"""

from __future__ import annotations

import copy
import logging
import os
import random
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np
import torch
import yaml

logger = logging.getLogger(__name__)

DEFAULT_DRIVE_ROOT = "/content/drive/MyDrive/yteflow"

_SUBDIR_KEYS = (
    "raw_dir",
    "splits_dir",
    "cache_dir",
    "tmp_dir",
    "checkpoints_dir",
    "samples_dir",
    "generated_dir",
    "outputs_dir",
    "logs_dir",
)


def seed_everything(seed: int) -> None:
    """Set deterministic random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _rebase_path(path_str: str, old_root: str, new_root: str) -> str:
    """Replace an old drive_root prefix with new_root cleanly."""
    old_norm = old_root.rstrip("/")
    new_norm = new_root.rstrip("/")
    if path_str == old_norm:
        return new_norm
    if path_str.startswith(old_norm + "/"):
        return new_norm + path_str[len(old_norm) :]
    return path_str


def load_config(
    config_path: str | Path,
    drive_root_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Load YAML config and optionally rebase all Drive paths to a custom root."""
    cfg_path = Path(config_path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f) or {}

    paths = cfg.setdefault("paths", {})
    orig_root = str(paths.get("drive_root", DEFAULT_DRIVE_ROOT))

    effective_root = drive_root_override or os.environ.get("YTEFLOW_DRIVE_ROOT")
    if effective_root and effective_root.rstrip("/") != orig_root.rstrip("/"):
        effective_root = str(Path(effective_root).expanduser())
        paths["drive_root"] = effective_root
        for key in _SUBDIR_KEYS:
            if key in paths and isinstance(paths[key], str):
                paths[key] = _rebase_path(paths[key], orig_root, effective_root)
        if "kaggle_key_candidates" in paths and isinstance(
            paths["kaggle_key_candidates"], list
        ):
            paths["kaggle_key_candidates"] = [
                _rebase_path(p, orig_root, effective_root)
                for p in paths["kaggle_key_candidates"]
            ]

    # Fill any missing subdir keys from drive_root
    root = Path(paths.get("drive_root", DEFAULT_DRIVE_ROOT))
    default_subdirs = {
        "raw_dir": root / "raw",
        "splits_dir": root / "splits",
        "cache_dir": root / "cache",
        "tmp_dir": root / "tmp",
        "checkpoints_dir": root / "checkpoints",
        "samples_dir": root / "samples",
        "generated_dir": root / "generated",
        "outputs_dir": root / "outputs",
        "logs_dir": root / "logs",
    }
    for key, default_val in default_subdirs.items():
        paths.setdefault(key, str(default_val))

    return copy.deepcopy(cfg)


def setup_drive_workspace(
    cfg: Dict[str, Any],
    create_dirs: bool = True,
    configure_env_caches: bool = True,
) -> Dict[str, Path]:
    """Create Drive folders and redirect temp/cache directories onto Google Drive.

    In Google Colab, warns if `/content/drive/MyDrive` appears unmounted.
    """
    paths_cfg = cfg["paths"]
    drive_root = Path(paths_cfg["drive_root"])

    if (
        str(drive_root).startswith("/content/drive/")
        and Path("/content").exists()
        and not Path("/content/drive/MyDrive").exists()
    ):
        logger.warning(
            "Google Drive does not appear mounted at /content/drive/MyDrive. "
            "Run `from google.colab import drive; drive.mount('/content/drive')` first."
        )

    resolved: Dict[str, Path] = {"drive_root": drive_root}
    for key in _SUBDIR_KEYS:
        resolved[key] = Path(paths_cfg[key])

    tmp_dir = resolved["tmp_dir"]
    resolved["hf_cache_dir"] = tmp_dir / "hf_cache"
    resolved["torch_cache_dir"] = tmp_dir / "torch_cache"
    resolved["timm_cache_dir"] = tmp_dir / "timm_cache"
    resolved["kaggle_tmp_dir"] = tmp_dir / "kaggle"
    resolved["keys_dir"] = drive_root / "keys"

    if create_dirs:
        for path in resolved.values():
            path.mkdir(parents=True, exist_ok=True)

    if configure_env_caches:
        # Redirect temporary files and pretrained weight caches onto Google Drive
        os.environ["TMPDIR"] = str(tmp_dir)
        os.environ["TEMP"] = str(tmp_dir)
        os.environ["TMP"] = str(tmp_dir)
        tempfile.tempdir = str(tmp_dir)

        os.environ["HF_HOME"] = str(resolved["hf_cache_dir"])
        os.environ["HUGGINGFACE_HUB_CACHE"] = str(resolved["hf_cache_dir"] / "hub")
        os.environ["DIFFUSERS_CACHE"] = str(resolved["hf_cache_dir"] / "diffusers")
        os.environ["TORCH_HOME"] = str(resolved["torch_cache_dir"])
        os.environ["TIMM_CACHE_DIR"] = str(resolved["timm_cache_dir"])
        # Google Drive FUSE on Colab frequently fails POSIX flock on HDF5 files
        os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

    return resolved


def select_device(
    requested: str = "cuda",
    require_gpu: bool = False,
) -> torch.device:
    """Select compute device, preferring CUDA GPU on Colab."""
    req = (requested or "cuda").lower()
    if req.startswith("cuda"):
        if torch.cuda.is_available():
            device = torch.device(req)
            idx = device.index if device.index is not None else 0
            props = torch.cuda.get_device_properties(idx)
            vram_gb = props.total_memory / (1024**3)
            logger.info("Using CUDA GPU: %s (%.1f GB VRAM)", props.name, vram_gb)
            return device
        if require_gpu:
            raise RuntimeError(
                "CUDA GPU is required (--require-gpu) but torch.cuda.is_available() is False. "
                "Enable GPU in Colab via Runtime -> Change runtime type -> Hardware accelerator -> GPU."
            )
        logger.warning(
            "CUDA GPU requested but not available; falling back to CPU (suitable only for debug/tests)."
        )
        return torch.device("cpu")
    return torch.device(req)


def resolve_amp_dtype(
    requested_dtype: str,
    device: torch.device,
) -> Tuple[bool, torch.dtype, bool]:
    """Return (amp_enabled, amp_dtype, use_grad_scaler) tailored for the active device."""
    if device.type != "cuda":
        return False, torch.float32, False

    req = (requested_dtype or "bfloat16").lower()
    if req in ("bfloat16", "bf16"):
        if torch.cuda.is_bf16_supported():
            return True, torch.bfloat16, False
        logger.warning(
            "GPU does not natively support bfloat16; falling back to float16 with GradScaler."
        )
        return True, torch.float16, True
    if req in ("float16", "fp16"):
        return True, torch.float16, True
    return False, torch.float32, False


def atomic_torch_save(obj: Any, target_path: str | Path) -> Path:
    """Save a PyTorch object atomically inside the target Drive directory."""
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    torch.save(obj, tmp_path)
    os.replace(tmp_path, target)
    return target


def find_existing_path(candidates: Iterable[str | Path]) -> Optional[Path]:
    """Return the first existing Path among candidate paths."""
    for candidate in candidates:
        p = Path(candidate).expanduser()
        if p.exists():
            return p
    return None
