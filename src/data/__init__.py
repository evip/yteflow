"""Data loading, patient-level splitting, and VAE latent caching."""

from src.data.isic_dataset import (
    ISIC2024Dataset,
    LatentCacheDataset,
    build_image_transform,
    create_patient_level_splits,
    select_generative_subset,
)


def __getattr__(name: str):
    # Lazy import avoids runpy RuntimeWarning when running `python -m src.data.latent_cache`
    if name in ("VAELatentCodec", "encode_and_cache_latents"):
        from src.data import latent_cache

        return getattr(latent_cache, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ISIC2024Dataset",
    "LatentCacheDataset",
    "VAELatentCodec",
    "build_image_transform",
    "create_patient_level_splits",
    "encode_and_cache_latents",
    "select_generative_subset",
]
