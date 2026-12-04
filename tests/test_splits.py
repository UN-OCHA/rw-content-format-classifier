import pandas as pd

from rw_content_format_classifier.data import assign_splits
from rw_content_format_classifier.images import letterbox
from PIL import Image


def _row(**kw):
    base = dict(
        report_id=1,
        date_created="2025-01-01T00:00:00+00:00",
        in_classified_corpus=False,
        image_source="api_catalog",
        image_path="/tmp/x.png",
        title="Final title",
        classify_title=None,
        has_file=1,
        file_pagecount=3,
        classify_has_file=None,
        classify_file_pagecount=None,
        format_name="Map",
    )
    base.update(kw)
    return base


def _frame(rows):
    df = pd.DataFrame(rows)
    df["date_utc"] = pd.to_datetime(df["date_created"], utc=True)
    df["in_classified"] = df["in_classified_corpus"].astype(bool)
    return df


def test_pre_cutoff_rows_go_to_train_whatever_their_source():
    df = assign_splits(_frame([
        _row(report_id=1, date_created="2025-06-01T00:00:00+00:00"),
        _row(report_id=2, date_created="2026-03-31T23:00:00+00:00", image_source="pdf_render"),
    ]))
    assert list(df["split"]) == ["train", "train"]


def test_post_cutoff_classified_api_preview_is_val_then_test():
    classified = dict(in_classified_corpus=True, image_source="api_classified", classify_title="Pre-edit")
    df = assign_splits(_frame([
        _row(report_id=1, date_created="2026-05-01T00:00:00+00:00", **classified),
        _row(report_id=2, date_created="2026-08-01T00:00:00+00:00", **classified),
    ]))
    assert list(df["split"]) == ["val", "test"]


def test_post_cutoff_pdf_render_of_classified_report_is_excluded():
    df = assign_splits(_frame([
        _row(report_id=1, date_created="2026-08-01T00:00:00+00:00", in_classified_corpus=True,
             image_source="pdf_render", classify_title="Pre-edit"),
    ]))
    assert df["split"].iloc[0] == "excluded"


def test_post_cutoff_catalog_row_is_excluded_not_trained():
    df = assign_splits(_frame([_row(date_created="2026-08-01T00:00:00+00:00")]))
    assert df["split"].iloc[0] == "excluded"


def test_title_input_uses_pre_edit_title_for_classified_rows_only():
    df = assign_splits(_frame([
        _row(report_id=1, in_classified_corpus=True, classify_title="Pre-edit", title="Final"),
        _row(report_id=2, title="Catalog title"),
    ]))
    assert df.loc[0, "title_input"] == "Pre-edit" and bool(df.loc[0, "title_is_pre_edit"])
    assert df.loc[1, "title_input"] == "Catalog title" and not bool(df.loc[1, "title_is_pre_edit"])


def test_letterbox_pads_to_square_with_fill_colour():
    im = Image.new("RGB", (700, 100), (0, 0, 0))
    out = letterbox(im, size=224, fill=(255, 255, 255))
    assert out.size == (224, 224)
    assert out.getpixel((0, 0)) == (255, 255, 255)  # top padding
    assert out.getpixel((112, 112)) == (0, 0, 0)  # content in the middle
