# Sparsely Supervised Flow Matching (SSFM) on ISIC 2024 (`yteflow`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/evip/yteflow/blob/masster/notebooks/colab_runner.ipynb)

Mã nguồn nghiên cứu **Sparsely Supervised Flow Matching (SSFM)** sinh ảnh tổn thương da bệnh hiếm từ bộ dữ liệu **ISIC 2024**, tối ưu cho quy trình **GitHub (Code) + Google Drive (`yteflow`) + Google Colab Pro (GPU L4/A100)**. Bản thảo bài báo nằm tại [`paper/manuscript_v01.md`](paper/manuscript_v01.md).

## Kiến trúc Lưu trữ (Code vs. Data)

- **GitHub (`evip/yteflow`):** Chỉ lưu mã nguồn (`src/`, `scripts/`, `configs/`, `notebooks/`, `tests/`). Không commit dữ liệu ảnh, `.hdf5`, `.pt`/`.pth`.
- **Google Drive (`/content/drive/MyDrive/yteflow/`):** Lưu **toàn bộ** dữ liệu thô, dữ liệu tạm, cache, checkpoint và kết quả chạy:
  ```text
  /content/drive/MyDrive/yteflow/
  ├── keys/            # Đặt kaggle.json tại đây (hoặc /content/drive/MyDrive/keys/kaggle.json)
  ├── raw/             # Dữ liệu ISIC 2024 tải từ Kaggle (train-image.hdf5, train-metadata.csv)
  ├── splits/          # Tập chia Train/Val/Test theo patient_id (StratifiedGroupKFold)
  ├── cache/           # Latent VAE đã mã hóa trước (.pt) & feature DINOv2
  ├── tmp/             # Dữ liệu tạm (staging Kaggle, HF_HOME, TORCH_HOME, TIMM_CACHE_DIR, TMPDIR)
  ├── checkpoints/     # Trọng số mô hình SSFM & classifier (auto-resume mỗi 10 epoch)
  ├── samples/         # Lưới ảnh 4x4 sinh định kỳ trong quá trình huấn luyện
  ├── generated/       # Ảnh tổn thương da sinh ra bởi ODE solver (NFE = 10, 20, 50)
  ├── outputs/         # Bảng kết quả đánh giá tổng hợp (.csv, .json): FID, NNDR, pAUC
  └── logs/            # Nhật ký huấn luyện và đánh giá (.jsonl)
  ```
- **Google Colab Pro (GPU):** Mount Google Drive, pull mã từ GitHub và chạy CLI trên GPU (`bfloat16` trên L4/A100, tự động fallback `float16` trên T4).

## Cấu trúc Thư mục Mã nguồn

```text
yteflow/
├── configs/
│   └── ssfm_isic2024.yaml     # Siêu tham số, ablation mask_ratio eta, đường dẫn Drive yteflow
├── src/
│   ├── utils/
│   │   └── drive_paths.py     # Quản lý thư mục Google Drive, TMPDIR/cache & GPU AMP
│   ├── data/
│   │   ├── isic_dataset.py    # Đọc HDF5 trên Drive + StratifiedGroupKFold theo patient_id
│   │   └── latent_cache.py    # Mã hóa trước latent VAE lưu lên Google Drive
│   ├── models/
│   │   ├── dit_small.py       # DiT-Small hỗ trợ điều kiện lớp y & CFG dropout 10%
│   │   └── flow_matching.py   # Optimal Transport Interpolant + ODE Euler/Midpoint/RK4 + EMA
│   ├── losses/
│   │   └── ssfm_loss.py       # Sparsely Supervised Flow Matching Loss với mask_ratio eta
│   └── metrics/
│       ├── memorization.py    # DINOv2 Nearest Neighbor Distance Ratio (NNDR) & Memorization Rate
│       └── clinical_eval.py   # ConvNeXt-Tiny / EfficientNet-B0 + ISIC 2024 pAUC (>=80% TPR)
├── scripts/
│   ├── download_data.py       # Tải ISIC 2024 từ Kaggle về /content/drive/MyDrive/yteflow/raw
│   ├── train.py               # Huấn luyện bfloat16, EMA, auto-resume, debug mode
│   ├── sample.py              # Sinh ảnh bằng ODE solver (NFE = 10, 20, 50)
│   └── evaluate.py            # Đánh giá tổng hợp FID, NNDR, pAUC -> CSV trên Google Drive
├── notebooks/
│   └── colab_runner.ipynb     # Notebook chạy nhanh trên Google Colab Pro (GPU)
└── tests/                     # Unit tests & pipeline smoke tests
```

## Quy trình Chạy nhanh trên Google Colab Pro (GPU)

1. Mở `notebooks/colab_runner.ipynb` trên Google Colab và chọn **Runtime -> Change runtime type -> GPU (L4 / A100)**.
2. Tải file `kaggle.json` lên Google Drive tại `/content/drive/MyDrive/yteflow/keys/kaggle.json`.
3. Chạy tuần tự các cell trong notebook:
   - Mount Google Drive
   - Clone / Pull repo `https://github.com/evip/yteflow.git`
   - Cài đặt thư viện
   - Tải dữ liệu ISIC 2024 & trích xuất cache latent về `/content/drive/MyDrive/yteflow/`
   - Chạy thử nghiệm nhanh `--debug` (2 epoch, 100 mẫu) trước khi chạy full:
     ```bash
     python scripts/train.py --config configs/ssfm_isic2024.yaml --mask-ratio 0.85 --debug --require-gpu
     ```
   - Huấn luyện đầy đủ (hỗ trợ `--resume` tự động khi Colab ngắt phiên):
     ```bash
     python scripts/train.py --config configs/ssfm_isic2024.yaml --mask-ratio 0.85 --resume --require-gpu
     ```
   - Sinh ảnh & Đánh giá (FID, DINOv2 NNDR, ISIC 2024 pAUC):
     ```bash
     python scripts/sample.py --config configs/ssfm_isic2024.yaml --nfe 10 20 50 --require-gpu
     python scripts/evaluate.py --config configs/ssfm_isic2024.yaml --require-gpu
     ```