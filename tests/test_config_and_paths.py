"""Unit tests for YAML config loading and Google Drive path management."""

from __future__ import annotations

import os
from pathlib import Path

import torch

from src.utils.drive_paths import (
    atomic_torch_save,
    load_config,
    resolve_amp_dtype,
    select_device,
    setup_drive_workspace,
)


def test_default_config_points_to_yteflow_drive() -> None:
    cfg = load_config("configs/ssfm_isic2024.yaml")
    assert cfg["paths"]["drive_root"] == "/content/drive/MyDrive/yteflow"
    for key in (
        "raw_dir",
        "splits_dir",
        "cache_dir",
        "tmp_dir",
        "checkpoints_dir",
        "samples_dir",
        "generated_dir",
        "outputs_dir",
        "logs_dir",
    ):
        assert cfg["paths"][key].startswith("/content/drive/MyDrive/yteflow/")
    assert cfg["ssfm"]["ablation_mask_ratios"] == [0.0, 0.5, 0.85, 0.95, 0.98]


def test_drive_root_override_and_temp_redirection(tmp_path: Path) -> None:
    custom_root = tmp_path / "yteflow"
    cfg = load_config(
        "configs/ssfm_isic2024.yaml",
        drive_root_override=str(custom_root),
    )
    resolved = setup_drive_workspace(cfg, create_dirs=True, configure_env_caches=True)

    assert resolved["drive_root"] == custom_root
    assert resolved["raw_dir"] == custom_root / "raw"
    assert resolved["tmp_dir"] == custom_root / "tmp"
    assert resolved["outputs_dir"].is_dir()
    assert resolved["hf_cache_dir"].is_dir()
    assert os.environ["TMPDIR"] == str(custom_root / "tmp")
    assert os.environ["HF_HOME"] == str(custom_root / "tmp" / "hf_cache")
    assert os.environ["TORCH_HOME"] == str(custom_root / "tmp" / "torch_cache")


def test_atomic_torch_save_and_device_selection(tmp_path: Path) -> None:
    out_file = tmp_path / "ckpt" / "test.pt"
    atomic_torch_save({"step": 10, "tensor": torch.ones(2, 2)}, out_file)
    assert out_file.exists()
    assert not out_file.with_suffix(".pt.tmp").exists()
    loaded = torch.load(out_file, weights_only=True)
    assert loaded["step"] == 10

    dev = select_device("cpu", require_gpu=False)
    assert dev.type == "cpu"
    enabled, dtype, scaler = resolve_amp_dtype("bfloat16", dev)
    assert not enabled
    assert dtype == torch.float32
    assert not scaler
