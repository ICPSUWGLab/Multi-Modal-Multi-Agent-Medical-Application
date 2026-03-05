import pipeline.web_inference_orchestrator as orch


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
                "record_id": "ignored",
            }
        ]
    }
    out = orch._build_user_model_predictions(inp)
    assert len(out) == 1
    assert out[0]["model_slug"] == "alzheimer_s_disease_dataset"
    assert out[0]["alzheimers_yes_no"] == "yes"
    assert "record_id" not in out[0]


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

