"""Frozen stock MobileNetV4 features for the training table.

The backbone is the stock ImageNet model, not our fine-tuned one. Images are converted to RGB,
letterboxed to IMAGE_SIZE with LETTERBOX_FILL, and normalized with ImageNet statistics.
Features are cached in chunks so an interrupted run can resume.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from rw_content_format_classifier.config import (
    DATA_DIR,
    IMAGE_SIZE,
    LETTERBOX_FILL,
    MOBILENET_NAME,
)
from rw_content_format_classifier.images import letterbox, load_rgb

FEATURES_DIR = DATA_DIR / "features"


def _load_backbone():
    import timm

    model = timm.create_model(MOBILENET_NAME, pretrained=True, num_classes=0)
    model.eval()
    return model


def mobilenet_features(files: list[Path], batch_size: int = 64, model=None) -> np.ndarray:
    """Pooled MobileNetV4 features for a list of image files, in order."""
    import torch

    model = model or _load_backbone()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    feats = []
    with torch.no_grad():
        for start in range(0, len(files), batch_size):
            batch = [
                np.asarray(letterbox(load_rgb(f), IMAGE_SIZE, LETTERBOX_FILL))
                for f in files[start : start + batch_size]
            ]
            x = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).float() / 255.0
            feats.append(model((x - mean) / std).cpu().numpy())
    return np.concatenate(feats).astype(np.float32)


def extract_table_features(table: pd.DataFrame, chunk_size: int = 2000, name: str = "mobilenet") -> np.ndarray:
    """Features for every row of `table` (in order), cached per chunk under data/features/."""
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    files = list(table["image_file"].map(Path))
    model = _load_backbone()
    chunks = []
    for i, start in enumerate(range(0, len(files), chunk_size)):
        path = FEATURES_DIR / f"{name}_{i:03d}.npy"
        if path.exists():
            chunk = np.load(path)
        else:
            chunk = mobilenet_features(files[start : start + chunk_size], model=model)
            np.save(path, chunk)
            print(f"  features chunk {i} saved ({start + len(chunk)}/{len(files)})", flush=True)
        chunks.append(chunk)
    out = np.concatenate(chunks)
    np.save(FEATURES_DIR / f"{name}_all.npy", out)
    return out


def main() -> None:
    table = pd.read_csv(DATA_DIR / "training_table.csv", low_memory=False)
    table = table[table["split"] != "excluded"].reset_index(drop=True)
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    # Row order of every cached feature array. Ablations must align on report_id.
    table[["report_id", "split"]].to_csv(FEATURES_DIR / "rows.csv", index=False)
    feats = extract_table_features(table)
    print(f"Wrote {FEATURES_DIR / 'mobilenet_all.npy'} with shape {feats.shape}")


if __name__ == "__main__":
    main()
