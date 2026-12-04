"""Follow-up to dimension_sweep.py: the MLP head.

The sweep selected by val log loss, which penalises the MLP's overconfident probabilities
(val log loss ~1.3), even though the MLP had the highest val accuracy and macro-F1 (seed 0).
Here the MLP and the current v1 baseline are compared on val and test over seeds 0, 1 and 2,
using accuracy and macro-F1 (the metrics the MLP was ranked on). This is a post-hoc follow-up
of the sweep, so it is labelled as such. Test is reported for all three seeds.

Output: artifacts/metrics/mlp_followup.json

Run: PYTHONPATH=src:experiments python experiments/scripts/mlp_followup.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from rwcf_experiments.evaluate import accuracy, macro_f1, paired_ci  # noqa: E402

from dimension_sweep import BASELINE, fit_predict, test_arrays  # noqa: E402
from rw_content_format_classifier.config import METRICS_DIR  # noqa: E402
from rw_content_format_classifier.model import prepare  # noqa: E402

CANDIDATES = {
    "mlp_img64": dict(title="blink", image_dim=64, head="mlp", C=1.0),
    "mlp_img256": dict(title="blink", image_dim=256, head="mlp", C=1.0),
}
SEEDS = (0, 1, 2)


def val_arrays(setup: dict, proba: np.ndarray):
    mask = (setup["work"]["split"] == "val").to_numpy()
    y = setup["work"].loc[mask, "label_index"].astype(int).to_numpy()
    from rw_content_format_classifier.model import eval_weights
    return y, proba[mask].argmax(1), eval_weights(y, setup["prior"])


def main() -> None:
    setup = prepare()
    results = {"protocol": "post-hoc follow-up; ranked on accuracy and macro-F1; test reported for all seeds",
               "baseline": BASELINE, "candidates": CANDIDATES, "runs": []}
    for seed in SEEDS:
        probs = {"baseline": fit_predict(setup, seed=seed, **BASELINE)["proba"]}
        for name, cfg in CANDIDATES.items():
            probs[name] = fit_predict(setup, seed=seed, **cfg)["proba"]
        run = {"seed": seed}
        for split, arrays in (("val", val_arrays), ("test", test_arrays)):
            y, _, w = arrays(setup, probs["baseline"])
            preds = {k: arrays(setup, p)[1] for k, p in probs.items()}
            run[split] = {k: {"accuracy": round(float(accuracy(y, p, w)), 4),
                              "macro_f1": round(float(macro_f1(y, p, w)), 4)}
                          for k, p in preds.items()}
            run[split]["paired_vs_baseline"] = {
                k: {"accuracy": paired_ci(accuracy, y, preds[k], preds["baseline"], w)["diff"],
                    "macro_f1": paired_ci(macro_f1, y, preds[k], preds["baseline"], w)["diff"]}
                for k in CANDIDATES
            }
        results["runs"].append(run)
        print(f"seed {seed}: " + "  ".join(
            f"{k} test acc {run['test'][k]['accuracy']:.3f} mF1 {run['test'][k]['macro_f1']:.3f}"
            for k in ["baseline", *CANDIDATES]), flush=True)

    summary = {}
    for k in ["baseline", *CANDIDATES]:
        summary[k] = {
            split: {m: round(float(np.mean([r[split][k][m] for r in results["runs"]])), 4)
                    for m in ("accuracy", "macro_f1")}
            for split in ("val", "test")
        }
    results["mean_over_seeds"] = summary
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    path = METRICS_DIR / "mlp_followup.json"
    path.write_text(json.dumps(results, indent=2))
    print(json.dumps(summary, indent=2))
    print("Wrote", path)


if __name__ == "__main__":
    main()
