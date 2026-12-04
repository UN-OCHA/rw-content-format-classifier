"""Frozen-feature ablation ladder.

Same rows and splits throughout. Every model is trained on the train split and scored on
val (used to choose) and test (reported once). Output: artifacts/metrics/stage_b_ablation.json.

Ladder, one step at a time:
  L1 title only                       (blink, model input: pre-edit titles + corruption)
  L2 L1 + file / page-count features
  L3 L2 + source
  L4 L3 + aspect ratio
  L5 L4 + frozen MobileNetV4, PCA 32
  L6 L4 + frozen MobileNetV4, PCA 64
Arms (on L6 unless stated):
  potion      title encoder potion-multilingual-128M instead of blink
  no_corrupt  training titles without corruption
  final_eval  trained on pre-edit titles, scored with the final title (the cost of editing)
  image_only  side features + frozen image, no title
  gbdt        gradient-boosted upper bound on L6 inputs
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from rw_content_format_classifier.config import (
    CLASS_NAMES,
    METRICS_DIR,
)
from rwcf_experiments.evaluate import bootstrap_ci, score
from rw_content_format_classifier.side_features import SideFeatures
from rw_content_format_classifier.table import TITLE_MATRICES, load_table, title_matrices


def run_variant(
    name: str,
    table: pd.DataFrame,
    image: np.ndarray,
    titles: dict[str, np.ndarray],
    side: SideFeatures,
    *,
    title: str | None,
    side_groups: tuple[str, ...],
    image_k: int = 0,
    model: str = "logreg",
    eval_title: str | None = None,
) -> dict:
    """Fit on train, score val and test. `eval_title` overrides the title used at scoring time."""
    train = (table["split"] == "train").to_numpy()
    val = (table["split"] == "val").to_numpy()
    test = (table["split"] == "test").to_numpy()
    y = table["label_index"].astype(int).to_numpy()
    w = table["sample_weight"].to_numpy()

    side_x = side.transform(table, groups=side_groups) if side_groups else np.zeros((len(table), 0))
    blocks = [side_x]
    if title is not None:
        blocks.append(titles[title])
    if image_k:
        pca = PCA(n_components=image_k, random_state=0).fit(image[train])
        blocks.append(pca.transform(image))
    x = np.hstack(blocks)

    x_eval = x
    if eval_title is not None:
        eval_blocks = [side_x, titles[eval_title]]
        if image_k:
            eval_blocks.append(blocks[-1])
        x_eval = np.hstack(eval_blocks)

    if model == "logreg":
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    elif model == "mlp":  # hidden sizes (512, 128)
        clf = make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(512, 128), alpha=1e-4, max_iter=60,
                          early_stopping=True, n_iter_no_change=5, random_state=0),
        )
    elif model == "gbdt":
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, random_state=0)
    else:
        raise ValueError(model)
    if model in ("logreg", "mlp"):  # pipeline: the weight goes to the last step
        step = clf.steps[-1][0]
        clf.fit(x[train], y[train], **{f"{step}__sample_weight": w[train]})
    else:
        clf.fit(x[train], y[train], sample_weight=w[train])

    result = {"variant": name, "features": {"title": title or "none", "side": list(side_groups),
                                            "image_pca": image_k, "eval_title": eval_title or title or "none",
                                            "model": model, "dims": int(x.shape[1])}}
    for split_name, mask in (("val", val), ("test", test)):
        pred = clf.predict(x_eval[mask])
        result[split_name] = score(y[mask], pred)
        if split_name == "test":
            result["test_ci"] = bootstrap_ci(y[mask], pred)
    return result


def main() -> None:
    table, image = load_table()
    titles = title_matrices(table, keys=tuple(TITLE_MATRICES))
    side = SideFeatures().fit(table)
    side_all = ("file", "aspect", "source")
    variants = [
        dict(name="L1_title_only", title="blink", side_groups=()),
        dict(name="L2_title_file", title="blink", side_groups=("file",)),
        dict(name="L3_title_file_source", title="blink", side_groups=("file", "source")),
        dict(name="L4_title_side", title="blink", side_groups=side_all),
        dict(name="L5_title_side_img32", title="blink", side_groups=side_all, image_k=32),
        dict(name="L6_title_side_img64", title="blink", side_groups=side_all, image_k=64),
        dict(name="A_potion", title="potion", side_groups=side_all, image_k=64),
        dict(name="A_no_corrupt", title="blink_noc", side_groups=side_all, image_k=64),
        dict(name="A_final_eval", title="blink", side_groups=side_all, image_k=64, eval_title="blink_final"),
        dict(name="A_image_only", title=None, side_groups=side_all, image_k=64),
        dict(name="G1_gbdt_upper_bound", title="blink", side_groups=side_all, image_k=64, model="gbdt"),
        dict(name="M_potion_side_mlp", title="potion", side_groups=side_all, model="mlp"),
        dict(name="M_blink_side_mlp", title="blink", side_groups=side_all, model="mlp"),
        dict(name="M_blink_img64_mlp", title="blink", side_groups=side_all, image_k=64, model="mlp"),
        dict(name="M_blink_img64_mlp_no_corrupt", title="blink_noc", side_groups=side_all, image_k=64, model="mlp"),
        dict(name="M_potion_img64_mlp", title="potion", side_groups=side_all, image_k=64, model="mlp"),
    ]
    results = []
    for v in variants:
        print(f"-> {v['name']}", flush=True)
        results.append(run_variant(v.pop("name"), table, image, titles, side, **v))
        r = results[-1]
        print(f"   val macroF1 {r['val']['macro_f1']:.3f} acc {r['val']['accuracy']:.3f} | "
              f"test macroF1 {r['test']['macro_f1']:.3f} acc {r['test']['accuracy']:.3f}", flush=True)

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "class_names": CLASS_NAMES,
        "rows": {s: int((table["split"] == s).sum()) for s in ("train", "val", "test")},
        "sample_weight": "training table sample_weight (classified 1.0, others 0.4)",
        "results": results,
    }
    (METRICS_DIR / "stage_b_ablation.json").write_text(json.dumps(out, indent=2))
    print("Wrote", METRICS_DIR / "stage_b_ablation.json")


if __name__ == "__main__":
    main()
