import json
from pathlib import Path

import pytest


def _load_json(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


_TOP_LEVEL_KEYS = {
    "person_id",
    "diagnosis",
    "model_predictions",
    "csv_model_trace",
    "image_model_trace",
    "explanatory_images",
}

_DIAG_SOURCE_KEYS = {
    "tabular_model_majority",
    "single_tabular_vote",
    "first_tabular_model",
    "bn_inference.pred_state",
    "unavailable",
}

_MODEL_PRED_REQUIRED_KEYS = {
    "model_slug",
    "model_name",
    "model_type",
    "pred_label",
    "confidence",
}

_EXPLANATORY_IMAGE_KEYS = {
    "bn_overlay_png",
    "bn_structure_png",
    "association_heatmap_png",
    "cvar_distribution_png",
    "cvar_by_model_png",
}


def _assert_payload_contract(payload: dict, *, expected_yes_no: str, expected_binary: int) -> None:
    assert set(payload.keys()) == _TOP_LEVEL_KEYS

    assert payload["diagnosis"]["alzheimers_yes_no"] == expected_yes_no
    assert payload["diagnosis"]["alzheimers_binary"] == expected_binary
    assert payload["diagnosis"]["source"] in _DIAG_SOURCE_KEYS

    model_predictions = payload["model_predictions"]
    assert isinstance(model_predictions, list)
    assert model_predictions

    for row in model_predictions:
        assert _MODEL_PRED_REQUIRED_KEYS.issubset(set(row.keys()))
        if "alzheimers_yes_no" in row:
            assert row["alzheimers_yes_no"] in {"yes", "no"}

    explanatory_images = payload["explanatory_images"]
    assert isinstance(explanatory_images, dict)
    assert explanatory_images
    assert set(explanatory_images.keys()).issubset(_EXPLANATORY_IMAGE_KEYS)
    assert all(isinstance(v, str) and v for v in explanatory_images.values())

    csv_model_trace = payload["csv_model_trace"]
    assert isinstance(csv_model_trace, list)
    for item in csv_model_trace:
        assert isinstance(item, dict)
        assert isinstance(item.get("input_csv"), str) and item["input_csv"]
        preds = item.get("predictions")
        assert isinstance(preds, list)
        for pred in preds:
            assert isinstance(pred, dict)
            assert "model_slug" in pred
            assert "pred_label" in pred

    image_model_trace = payload["image_model_trace"]
    assert isinstance(image_model_trace, list)
    for item in image_model_trace:
        assert isinstance(item, dict)
        assert isinstance(item.get("input_image"), str) and item["input_image"]
        preds = item.get("predictions")
        assert isinstance(preds, list)
        for pred in preds:
            assert isinstance(pred, dict)
            assert "model_slug" in pred
            assert "pred_label" in pred


@pytest.mark.parametrize(
    "snapshot_path, expected_yes_no, expected_binary",
    [
        ("test/cases/no_result.json", "no", 0),
        ("test/cases/yes_result.json", "yes", 1),
    ],
)
def test_snapshot_case_contract(snapshot_path: str, expected_yes_no: str, expected_binary: int):
    payload = _load_json(snapshot_path)
    _assert_payload_contract(payload, expected_yes_no=expected_yes_no, expected_binary=expected_binary)

