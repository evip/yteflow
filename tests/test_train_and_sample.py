"""End-to-end smoke tests for SSFM training (--debug, --resume) and ODE sampling."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import yaml

from scripts.sample import main as sample_main
from scripts.train import main as train_main
from src.utils.drive_paths import atomic_torch_save


def _create_tiny_drive_and_config(tmp_path: Path) -> tuple[Path, Path]:
    drive_root = tmp_path / "yteflow"
    cache_dir = drive_root / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Create a tiny synthetic 16x16x4 latent cache (24 samples: 12 benign, 12 malignant)
    torch.manual_seed(7)
    n = 24
    latents = torch.randn(n, 4, 16, 16, dtype=torch.float16)
    labels = torch.tensor([0] * 12 + [1] * 12, dtype=torch.long)
    atomic_torch_save(
        {
            "latents": latents,
            "labels": labels,
            "isic_ids": [f"ISIC_{i:04d}" for i in range(n)],
            "patient_ids": [f"P_{i:03d}" for i in range(n)],
            "metadata": {"scaling_factor": 0.18215},
        },
        cache_dir / "isic2024_latents_train_debug.pt",
    )

    # Load base config and shrink DiT depth/width so CPU end-to-end test runs in seconds
    cfg = yaml.safe_load(Path("configs/ssfm_isic2024.yaml").read_text(encoding="utf-8"))
    cfg["model"].update(
        {
            "input_size": 16,
            "patch_size": 2,
            "in_channels": 4,
            "hidden_size": 64,
            "depth": 2,
            "num_heads": 4,
        }
    )
    cfg["debug"].update(
        {
            "max_samples": 24,
            "epochs": 2,
            "batch_size": 8,
            "save_every_epochs": 1,
            "sample_every_epochs": 2,
            "sample_nfe": 4,
        }
    )
    cfg_path = tmp_path / "tiny_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return drive_root, cfg_path


def test_train_debug_resume_and_sample_end_to_end(tmp_path: Path) -> None:
    drive_root, cfg_path = _create_tiny_drive_and_config(tmp_path)

    # 1) Initial 2-epoch debug training run
    train_main(
        [
            "--config",
            str(cfg_path),
            "--drive-root",
            str(drive_root),
            "--mask-ratio",
            "0.85",
            "--debug",
            "--no-vae-decode",
        ]
    )

    exp_name = "ssfm_eta085_dit_small_debug"
    ckpt_dir = drive_root / "checkpoints" / exp_name
    sample_dir = drive_root / "samples" / exp_name
    log_file = drive_root / "logs" / f"{exp_name}_train.jsonl"

    assert (ckpt_dir / "latest.pt").exists()
    assert (ckpt_dir / "best.pt").exists()
    assert (ckpt_dir / "epoch_0001.pt").exists()
    assert (ckpt_dir / "epoch_0002.pt").exists()
    assert (sample_dir / "epoch_0002.png").exists()
    assert log_file.exists()
    assert len(log_file.read_text(encoding="utf-8").strip().splitlines()) == 2

    # 2) Auto-resume to epoch 3
    train_main(
        [
            "--config",
            str(cfg_path),
            "--drive-root",
            str(drive_root),
            "--mask-ratio",
            "0.85",
            "--epochs",
            "3",
            "--debug",
            "--resume",
            "--no-vae-decode",
        ]
    )
    assert (ckpt_dir / "epoch_0003.pt").exists()
    assert len(log_file.read_text(encoding="utf-8").strip().splitlines()) == 3

    # 3) Sample with multiple NFE values (NFE=4 and NFE=8) onto Google Drive
    sample_main(
        [
            "--config",
            str(cfg_path),
            "--drive-root",
            str(drive_root),
            "--mask-ratio",
            "0.85",
            "--nfe",
            "4",
            "8",
            "--num-samples",
            "6",
            "--batch-size",
            "3",
            "--target-class",
            "1",
            "--debug",
            "--no-vae-decode",
        ]
    )

    for nfe in (4, 8):
        out_dir = drive_root / "generated" / exp_name / f"nfe_{nfe}"
        manifest_path = out_dir / "manifest.json"
        assert manifest_path.exists()
        assert (out_dir / "latents.pt").exists()
        assert (out_dir / "grid_4x4.png").exists()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["num_samples"] == 6
        assert len(manifest["images"]) == 6
        assert Path(manifest["images"][0]["path"]).exists()


def test_colab_notebook_is_valid_json_with_gpu_and_yteflow_paths() -> None:
    nb_path = Path("notebooks/colab_runner.ipynb")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["metadata"]["accelerator"] == "GPU"
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 5
    full_source = "\n".join("".join(c["source"]) for c in code_cells)
    assert "/content/drive/MyDrive/yteflow" in full_source
    assert "TMPDIR" in full_source
    assert "scripts/train.py" in full_source
    assert "scripts/evaluate.py" in full_source
