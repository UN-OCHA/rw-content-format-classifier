"""Reference inference for the exported title-image-fusion bundle.

This is what `ocha_ai_helper` has to reproduce. It needs no torch and no scikit-learn:
onnxruntime for the image backbone, model2vec for the title, numpy for the rest.

Bundle layout (artifacts/infer/title-image-fusion/):
- backbone.onnx (+ .data): MobileNetV4-small, input (1, 3, 224, 224) float32, output (1, 1280)
- head.npz: PCA, scaler, logistic regression and prior arrays (see `head_probabilities`)
- meta.json: class order, preprocessing, page bins, encoder id and revision, versions
- golden.json: inputs with expected probabilities, for regression tests
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from rw_content_format_classifier.config import INFER_DIR
from rw_content_format_classifier.images import letterbox

IMAGENET_MEAN = np.array((0.485, 0.456, 0.406), dtype=np.float32).reshape((3, 1, 1))
IMAGENET_STD = np.array((0.229, 0.224, 0.225), dtype=np.float32).reshape((3, 1, 1))


@dataclass
class Bundle:
    meta: dict
    head: dict[str, np.ndarray]
    session: object  # onnxruntime.InferenceSession
    encoder: object  # model2vec.StaticModel

    @property
    def class_names(self) -> list[str]:
        return self.meta["class_names"]


def load_encoder(meta: dict):
    """The title encoder at the pinned revision (downloads it when it is not cached)."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    from model2vec import StaticModel

    spec = meta["title_encoder"]
    try:  # no network call when the revision is already cached
        path = snapshot_download(spec["id"], revision=spec["revision"], local_files_only=True)
    except LocalEntryNotFoundError:
        path = snapshot_download(spec["id"], revision=spec["revision"])
    return StaticModel.from_pretrained(path)


def load_bundle(path: str | Path = INFER_DIR, encoder=None) -> Bundle:
    import onnxruntime as ort

    path = Path(path)
    meta = json.loads((path / "meta.json").read_text())
    with np.load(path / "head.npz") as npz:
        head = {k: npz[k] for k in npz.files}
    ort.disable_telemetry_events()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(path / "backbone.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
    )
    return Bundle(meta=meta, head=head, session=session, encoder=encoder or load_encoder(meta))


# --- features -----------------------------------------------------------------------------


def pages_features(pagecount: float | int | None, meta: dict) -> np.ndarray:
    """[missing, one bin per page range..., standardized log1p pages]; no has_file column."""
    spec = meta["pages"]
    edges = spec["bin_edges"]
    out = np.zeros(len(spec["bin_names"]) + 2, dtype=np.float64)
    if pagecount is None or (isinstance(pagecount, float) and np.isnan(pagecount)):
        out[0] = 1.0  # file without a page count
        return out
    # Bin i covers edges[i] <= pages < edges[i + 1]; anything below edges[1] is the first bin.
    out[1 + sum(1 for e in edges[1:] if pagecount >= e)] = 1.0
    out[-1] = (np.log1p(pagecount) - spec["log_pages_mean"]) / spec["log_pages_std"]
    return out


def preprocess_image(image: Image.Image, meta: dict) -> np.ndarray:
    """RGB, letterbox to a square with the fill colour, ImageNet normalization; float32 NCHW."""
    spec = meta["image"]
    boxed = letterbox(image.convert("RGB"), spec["size"], tuple(spec["letterbox_fill"]))
    array = np.asarray(boxed, dtype=np.float32) / 255.0
    array = np.transpose(array, (2, 0, 1))
    return np.expand_dims((array - IMAGENET_MEAN) / IMAGENET_STD, axis=0).astype(np.float32)


def image_features(bundle: Bundle, image: Image.Image) -> np.ndarray:
    """Pooled backbone features, shape (1280,)."""
    batch = preprocess_image(image, bundle.meta)
    name = bundle.session.get_inputs()[0].name
    return np.asarray(bundle.session.run(None, {name: batch})[0])[0]


def title_embedding(bundle: Bundle, title: str) -> np.ndarray:
    spec = bundle.meta["title_encoder"]
    return bundle.encoder.encode([title], max_length=spec["max_length"])[0].astype(np.float32)


# --- head ---------------------------------------------------------------------------------


def head_probabilities(head: dict[str, np.ndarray], title: np.ndarray, pages: np.ndarray, image: np.ndarray) -> np.ndarray:
    """Prior-corrected class probabilities for a batch.

    title (n, 256), pages (n, 9), image (n, 1280) raw backbone features.
    Steps: PCA, concatenate [title, pages, pca], standardize, softmax regression, prior ratio.
    """
    pca = (image - head["pca_mean"]) @ head["pca_components"].T
    x = np.hstack([title, pages, pca])
    x = (x - head["scaler_mean"]) / head["scaler_scale"]
    logits = x @ head["coef"].T + head["intercept"]
    logits -= logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    p /= p.sum(axis=1, keepdims=True)
    p = p * head["prior_ratio"]
    return p / p.sum(axis=1, keepdims=True)


def classify(bundle: Bundle, title: str, image: Image.Image, pagecount: int | None = None) -> dict:
    """Label and per-format probabilities for one report."""
    proba = head_probabilities(
        bundle.head,
        title_embedding(bundle, title)[None, :],
        pages_features(pagecount, bundle.meta)[None, :],
        image_features(bundle, image)[None, :],
    )[0]
    names = bundle.class_names
    return {
        "label": names[int(proba.argmax())],
        "probabilities": {name: float(p) for name, p in zip(names, proba)},
    }


def decode_image(image_base64: str) -> Image.Image:
    """Raw or data-URL base64 to a PIL image."""
    payload = image_base64
    if payload.lstrip().startswith("data:") and "," in payload:
        payload = payload.split(",", 1)[1]
    return Image.open(BytesIO(base64.b64decode(payload, validate=True))).convert("RGB")
