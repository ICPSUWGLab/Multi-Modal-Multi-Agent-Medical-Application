import pipeline.web_inference_orchestrator as orch
from pathlib import Path


def test_derive_alzheimers_inference_prefers_tabular_majority_over_bn():
    model_inference = {
        "rows": [
            {"model_slug": "alzheimer_s_disease_dataset", "pred_label": 1, "confidence": 0.9},
            {"model_slug": "alzheimers_prediction_dataset_global", "pred_label": 1, "confidence": 0.8},
        ]
    }
    bn_inference = {"rows": [{"pred_state": 0, "pred_prob": 1.0}]}

    out = orch._derive_alzheimers_inference(model_inference=model_inference, bn_inference=bn_inference)
    assert out["final_yes_no"] == "yes"
    assert out["final_binary"] == 1
    assert out["final_source"] == "tabular_model_majority"


def test_derive_alzheimers_inference_uses_single_tabular_vote():
    model_inference = {
        "rows": [
            {"model_slug": "alzheimer_s_disease_dataset", "pred_label": 0, "confidence": 0.9},
        ]
    }
    bn_inference = {"rows": []}

    out = orch._derive_alzheimers_inference(model_inference=model_inference, bn_inference=bn_inference)
    assert out["final_yes_no"] == "no"
    assert out["final_binary"] == 0
    assert out["final_source"] == "tabular_model_majority"


def test_derive_alzheimers_inference_falls_back_to_bn_when_no_tabular_votes():
    model_inference = {"rows": []}
    bn_inference = {"rows": [{"pred_state": 1, "pred_prob": 0.88}]}

    out = orch._derive_alzheimers_inference(model_inference=model_inference, bn_inference=bn_inference)
    assert out["final_yes_no"] == "yes"
    assert out["final_binary"] == 1
    assert out["final_source"] == "bn_inference.pred_state"


def test_build_user_model_predictions_compacts_fields():
    inp = {
        "rows": [
            {
                "model_slug": "alzheimer_s_disease_dataset",
                "model_name": "a.pkl",
                "model_type": "tabular",
                "pred_label": 1,
                "confidence": 0.91,
                "input_path": "artifacts/web_requests/req_x/inputs/img1.jpg",
                "record_id": "ignored",
            }
        ]
    }
    out = orch._build_user_model_predictions(inp)
    assert len(out) == 1
    assert out[0]["model_slug"] == "alzheimer_s_disease_dataset"
    assert out[0]["alzheimers_yes_no"] == "yes"
    assert out[0]["input_path"] == "artifacts/web_requests/req_x/inputs/img1.jpg"
    assert "record_id" not in out[0]


def test_build_user_image_model_trace_groups_predictions_by_input_image():
    inp = {
        "rows": [
            {
                "model_slug": "alzheimer_mri_4_classes_dataset",
                "model_name": "a.pt",
                "model_type": "image",
                "pred_label": 1,
                "pred_class": "MildDemented",
                "confidence": 0.82,
                "input_path": "artifacts/web_requests/req_x/inputs/img1.jpg",
            },
            {
                "model_slug": "alzheimer_s_disease_multiclass_images_dataset",
                "model_name": "b.pt",
                "model_type": "image",
                "pred_label": 0,
                "pred_class": "NonDemented",
                "confidence": 0.73,
                "input_path": "artifacts/web_requests/req_x/inputs/img1.jpg",
            },
            {
                "model_slug": "alzheimer_s_disease_dataset",
                "model_name": "c.pkl",
                "model_type": "tabular",
                "pred_label": 1,
                "confidence": 0.91,
            },
        ]
    }

    out = orch._build_user_image_model_trace(inp)
    assert len(out) == 1
    assert out[0]["input_image"] == "artifacts/web_requests/req_x/inputs/img1.jpg"
    assert len(out[0]["predictions"]) == 2
    assert out[0]["predictions"][0]["model_slug"] == "alzheimer_mri_4_classes_dataset"


def test_build_user_csv_model_trace_groups_predictions_by_input_csv():
    inp = {
        "rows": [
            {
                "model_slug": "alzheimer_s_disease_dataset",
                "model_name": "a.pkl",
                "model_type": "tabular",
                "pred_label": 1,
                "pred_class": "yes",
                "true_label": 1,
                "confidence": 0.91,
                "correct": 1,
                "input_path": "artifacts/web_requests/req_x/inputs/csv1_normalized.csv",
            },
            {
                "model_slug": "alzheimers_prediction_dataset_global",
                "model_name": "b.pkl",
                "model_type": "tabular",
                "pred_label": 0,
                "confidence": 0.73,
                "input_path": "artifacts/web_requests/req_x/inputs/csv1_normalized.csv",
            },
            {
                "model_slug": "alzheimer_mri_4_classes_dataset",
                "model_name": "c.pt",
                "model_type": "image",
                "pred_label": 1,
                "confidence": 0.82,
                "input_path": "artifacts/web_requests/req_x/inputs/img1.jpg",
            },
        ]
    }

    out = orch._build_user_csv_model_trace(inp)
    assert len(out) == 1
    assert out[0]["input_csv"] == "artifacts/web_requests/req_x/inputs/csv1_normalized.csv"
    assert len(out[0]["predictions"]) == 2
    assert out[0]["predictions"][0]["model_slug"] == "alzheimer_s_disease_dataset"
    assert out[0]["predictions"][0]["true_label"] == 1


def test_build_user_explanatory_images_filters_to_expected_keys():
    artifacts = {
        "bn_overlay_png": "a.png",
        "bn_structure_png": "b.png",
        "association_heatmap_png": "c.png",
        "cvar_distribution_png": "e.png",
        "cvar_by_model_png": "d.png",
        "person_manifest_csv": "ignore.csv",
    }
    out = orch._build_user_explanatory_images(artifacts)
    assert out == {
        "bn_overlay_png": "a.png",
        "bn_structure_png": "b.png",
        "association_heatmap_png": "c.png",
        "cvar_distribution_png": "e.png",
        "cvar_by_model_png": "d.png",
    }


def test_assign_image_uploads_to_slugs_maps_all_images_to_each_model():
    image_paths = [Path("inputs/img1.jpg"), Path("inputs/img2.jpg")]
    image_slugs = [
        "alzheimer_mri_4_classes_dataset",
        "alzheimer_s_disease_multiclass_images_dataset",
    ]

    out = orch._assign_image_uploads_to_slugs(
        image_upload_paths=image_paths,
        image_slugs=image_slugs,
    )

    assert set(out.keys()) == set(image_slugs)
    for slug in image_slugs:
        assert out[slug] == image_paths

