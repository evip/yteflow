"""Anti-memorization (DINOv2 NNDR) and clinical pAUC evaluation metrics."""

from src.metrics.clinical_eval import (
    SyntheticImageDataset,
    build_clinical_classifier,
    compute_clinical_metrics,
    compute_isic_pauc,
    run_clinical_augmentation_comparison,
    train_and_evaluate_classifier,
)
from src.metrics.memorization import (
    DINOv2FeatureExtractor,
    ImagePathDataset,
    compute_nndr_metrics,
    load_or_extract_features,
)

__all__ = [
    "DINOv2FeatureExtractor",
    "ImagePathDataset",
    "SyntheticImageDataset",
    "build_clinical_classifier",
    "compute_clinical_metrics",
    "compute_isic_pauc",
    "compute_nndr_metrics",
    "load_or_extract_features",
    "run_clinical_augmentation_comparison",
    "train_and_evaluate_classifier",
]
