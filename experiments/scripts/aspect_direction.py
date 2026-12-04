"""Does the aspect ratio move predictions toward or away from the editor?

Refits v1 with and without the aspect block (same balanced sample, seed 0, prior correction)
and compares the two predictions on the validation split only. Test is not used.

For each validation report whose format changes when the aspect ratio is removed:
- aspect helps: the full model matches the editor and the model without aspect does not
- aspect hurts: the model without aspect matches the editor and the full model does not
- both wrong / both right: neither version matches, or both do

Output: artifacts/metrics/aspect_direction.json

Run: PYTHONPATH=src:experiments:experiments/scripts python experiments/scripts/aspect_direction.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from part_contributions import BLOCKS, fit_model  # noqa: E402

from rw_content_format_classifier.config import CLASS_NAMES, METRICS_DIR  # noqa: E402
from rw_content_format_classifier.model import prepare  # noqa: E402


def main() -> None:
    setup = prepare()
    work = setup["work"]
    val = np.flatnonzero((work["split"] == "val").to_numpy())
    editor = work["label_index"].astype(int).to_numpy()[val]
    aspect = work["image_aspect"].astype(float).to_numpy()[val]

    full = fit_model(setup, BLOCKS, use_image=True)["proba"][val].argmax(1)
    no_aspect = fit_model(setup, ("title", "pages"), use_image=True)["proba"][val].argmax(1)

    changed = full != no_aspect
    full_right = full == editor
    no_right = no_aspect == editor

    helps = changed & full_right & ~no_right
    hurts = changed & no_right & ~full_right
    both_wrong = changed & ~full_right & ~no_right
    both_right = changed & full_right & no_right  # cannot happen when the predictions differ
    net = int(helps.sum() - hurts.sum())

    def side(mask: np.ndarray) -> dict:
        return {"n": int(mask.sum()), "landscape": int((mask & (aspect > 1)).sum()),
                "portrait": int((mask & (aspect < 1)).sum())}

    moves = Counter()
    for i in np.flatnonzero(changed):
        moves[(CLASS_NAMES[no_aspect[i]], CLASS_NAMES[full[i]])] += 1
    top_moves = [{"without_aspect": a, "with_aspect": b, "n": n} for (a, b), n in moves.most_common(8)]

    results = {
        "split": "val",
        "n": int(len(val)),
        "changed": int(changed.sum()),
        "aspect_helps": side(helps),
        "aspect_hurts": side(hurts),
        "both_wrong": side(both_wrong),
        "both_right_when_changed": int(both_right.sum()),
        "net_agreements_gained_by_aspect": net,
        "full_agreement_with_editor": round(float(full_right.mean()), 4),
        "no_aspect_agreement_with_editor": round(float(no_right.mean()), 4),
        "top_moves": top_moves,
    }
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    path = METRICS_DIR / "aspect_direction.json"
    path.write_text(json.dumps(results, indent=2))

    print(f"validation reports: {len(val)}, changed when aspect is removed: {int(changed.sum())}")
    print(f"  aspect helps (full matches editor, no-aspect does not): {helps.sum()}"
          f"  (landscape {results['aspect_helps']['landscape']}, portrait {results['aspect_helps']['portrait']})")
    print(f"  aspect hurts (no-aspect matches editor, full does not): {hurts.sum()}"
          f"  (landscape {results['aspect_hurts']['landscape']}, portrait {results['aspect_hurts']['portrait']})")
    print(f"  both wrong: {both_wrong.sum()}")
    print(f"  net agreements gained by keeping aspect: {net}")
    print(f"editor agreement: full {results['full_agreement_with_editor']:.1%}, "
          f"no aspect {results['no_aspect_agreement_with_editor']:.1%}")
    print("most common moves (without aspect -> with aspect):")
    for m in top_moves:
        print(f"  {m['without_aspect']:28s} -> {m['with_aspect']:28s} {m['n']}")
    print("Wrote", path)


if __name__ == "__main__":
    main()
