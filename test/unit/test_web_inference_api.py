import json
from dataclasses import asdict
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

import api.web_inference_api as api
from pipeline.web_inference_orchestrator import WebInferenceConfig


def test_health_returns_status_and_config():
    cfg = WebInferenceConfig(python_exe="C:/fake/python.exe", models_dir="models")
    app = api.build_app(cfg)
    client = TestClient(app)

    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["config"] == asdict(cfg)


def _diag_payload(label: str) -> dict:
    return {
        "person_id": "pid-77",
        "diagnosis": {
            "alzheimers_yes_no": label,
            "alzheimers_binary": 1 if label == "yes" else 0,
            "source": "tabular_model_majority",
        },
        "model_predictions": [
            {
                "model_slug": "alzheimer_s_disease_dataset",
                "pred_label": 1 if label == "yes" else 0,
                "confidence": 0.91,
            }
        ],
        "csv_model_trace": [],
        "image_model_trace": [],
        "explanatory_images": {"bn_overlay_png": "artifacts/x.png"},
    }


def _write_png(path: Path, payload: bytes | None = None) -> bytes:
    data = payload or b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0DIHDR"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


def _seed_request_summary(
    *,
    requests_root: Path,
    request_id: str,
    image_map: dict[str, str],
) -> Path:
    request_dir = requests_root / request_id
    request_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "person_id": "pid-77",
        "diagnosis": {
            "alzheimers_yes_no": "yes",
            "alzheimers_binary": 1,
            "source": "first_tabular_model",
        },
        "model_predictions": [],
        "csv_model_trace": [],
        "image_model_trace": [],
        "explanatory_images": image_map,
    }
    (request_dir / "result_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return request_dir


def test_infer_upload_accepts_repeated_fields_and_returns_inference(monkeypatch):
    cfg = WebInferenceConfig(python_exe="C:/fake/python.exe", models_dir="models")

    def fake_run_upload_inference(*, csv_uploads, image_uploads, config, person_id):
        assert len(csv_uploads) == 2
        assert len(image_uploads) == 2
        assert config == cfg
        assert person_id == "pid-77"
        assert csv_uploads[0].field_name == "csv"
        assert image_uploads[0].field_name == "img"
        return _diag_payload("no")

    monkeypatch.setattr(api, "run_upload_inference", fake_run_upload_inference)

    app = api.build_app(cfg)
    client = TestClient(app)

    files = [
        ("csv", ("a.csv", b"x,y\n1,2\n", "text/csv")),
        ("csv", ("b.csv", b"u,v\n3,4\n", "text/csv")),
        ("img", ("i1.jpg", b"fakeimg1", "image/jpeg")),
        ("img", ("i2.jpg", b"fakeimg2", "image/jpeg")),
    ]
    resp = client.post("/infer/upload", data={"person_id": "pid-77"}, files=files)

    assert resp.status_code == 200
    body = resp.json()
    assert body["diagnosis"]["alzheimers_yes_no"] == "no"
    assert "model_predictions" in body


def test_infer_upload_rejects_when_no_uploads_provided():
    cfg = WebInferenceConfig()
    app = api.build_app(cfg)
    client = TestClient(app)

    resp = client.post("/infer/upload", data={"person_id": "only-text"})
    assert resp.status_code == 400
    body = resp.json()
    assert "No uploads received" in body["detail"]


def test_api_explicit_no_response_from_models(monkeypatch):
    cfg = WebInferenceConfig()

    def fake_run_upload_inference(*, csv_uploads, image_uploads, config, person_id):
        return _diag_payload("no")

    monkeypatch.setattr(api, "run_upload_inference", fake_run_upload_inference)

    app = api.build_app(cfg)
    client = TestClient(app)
    files = [
        ("csv", ("a.csv", b"x,y\n1,2\n", "text/csv")),
        ("csv", ("b.csv", b"u,v\n3,4\n", "text/csv")),
        ("img", ("i1.jpg", b"fakeimg1", "image/jpeg")),
        ("img", ("i2.jpg", b"fakeimg2", "image/jpeg")),
    ]
    resp = client.post("/infer/upload", files=files)
    assert resp.status_code == 200
    body = resp.json()
    assert body["diagnosis"]["alzheimers_yes_no"] == "no"
    assert body["diagnosis"]["alzheimers_binary"] == 0


def test_api_explicit_yes_response_from_models(monkeypatch):
    cfg = WebInferenceConfig()

    def fake_run_upload_inference(*, csv_uploads, image_uploads, config, person_id):
        return _diag_payload("yes")

    monkeypatch.setattr(api, "run_upload_inference", fake_run_upload_inference)

    app = api.build_app(cfg)
    client = TestClient(app)
    files = [
        ("csv", ("a.csv", b"x,y\n1,2\n", "text/csv")),
        ("csv", ("b.csv", b"u,v\n3,4\n", "text/csv")),
        ("img", ("i1.jpg", b"fakeimg1", "image/jpeg")),
        ("img", ("i2.jpg", b"fakeimg2", "image/jpeg")),
    ]
    resp = client.post("/infer/upload", files=files)
    assert resp.status_code == 200
    body = resp.json()
    assert body["diagnosis"]["alzheimers_yes_no"] == "yes"
    assert body["diagnosis"]["alzheimers_binary"] == 1


def test_infer_upload_accepts_legacy_field_names(monkeypatch):
    cfg = WebInferenceConfig()

    def fake_run_upload_inference(*, csv_uploads, image_uploads, config, person_id):
        assert [u.field_name for u in csv_uploads] == ["csv1", "csv2"]
        assert [u.field_name for u in image_uploads] == ["img1", "img2"]
        return _diag_payload("no")

    monkeypatch.setattr(api, "run_upload_inference", fake_run_upload_inference)
    app = api.build_app(cfg)
    client = TestClient(app)

    files = [
        ("csv1", ("a.csv", b"x,y\n1,2\n", "text/csv")),
        ("csv2", ("b.csv", b"u,v\n3,4\n", "text/csv")),
        ("img1", ("i1.jpg", b"fakeimg1", "image/jpeg")),
        ("img2", ("i2.jpg", b"fakeimg2", "image/jpeg")),
    ]
    resp = client.post("/infer/upload", files=files)
    assert resp.status_code == 200
    assert resp.json()["diagnosis"]["alzheimers_yes_no"] == "no"


def test_infer_upload_handles_runtime_error_as_500(monkeypatch):
    cfg = WebInferenceConfig()

    def fake_run_upload_inference(*, csv_uploads, image_uploads, config, person_id):
        raise RuntimeError("pipeline blew up")

    monkeypatch.setattr(api, "run_upload_inference", fake_run_upload_inference)
    app = api.build_app(cfg)
    client = TestClient(app)

    files = [("csv", ("a.csv", b"x,y\n1,2\n", "text/csv"))]
    resp = client.post("/infer/upload", files=files)
    assert resp.status_code == 500
    assert "pipeline blew up" in resp.json()["detail"]


def test_infer_upload_handles_unexpected_error_as_500(monkeypatch):
    cfg = WebInferenceConfig()

    def fake_run_upload_inference(*, csv_uploads, image_uploads, config, person_id):
        raise Exception("unexpected")

    monkeypatch.setattr(api, "run_upload_inference", fake_run_upload_inference)
    app = api.build_app(cfg)
    client = TestClient(app)

    files = [("csv", ("a.csv", b"x,y\n1,2\n", "text/csv"))]
    resp = client.post("/infer/upload", files=files)
    assert resp.status_code == 500
    assert "Unhandled server error" in resp.json()["detail"]


@pytest.mark.parametrize(
    "field_name",
    ["image", "img", "img_extra"],
)
def test_infer_upload_recognizes_image_prefixed_fields(monkeypatch, field_name):
    cfg = WebInferenceConfig()

    def fake_run_upload_inference(*, csv_uploads, image_uploads, config, person_id):
        assert len(csv_uploads) == 1
        assert len(image_uploads) == 1
        return _diag_payload("yes")

    monkeypatch.setattr(api, "run_upload_inference", fake_run_upload_inference)
    app = api.build_app(cfg)
    client = TestClient(app)

    files = [
        ("csv", ("a.csv", b"x,y\n1,2\n", "text/csv")),
        (field_name, ("i1.jpg", b"fakeimg1", "image/jpeg")),
    ]
    resp = client.post("/infer/upload", files=files)
    assert resp.status_code == 200


def test_infer_upload_maps_explanatory_images_to_absolute_urls(monkeypatch, tmp_path):
    requests_root = tmp_path / "web_requests"
    req_id = "req_20260305T000000Z_abc12345"
    img_rel = f"artifacts/web_requests/{req_id}/artifacts/bn_inference/bn_graph_inference_overlay_pid-77.png"

    _seed_request_summary(
        requests_root=requests_root,
        request_id=req_id,
        image_map={"bn_overlay_png": img_rel},
    )
    _write_png(requests_root / req_id / "artifacts" / "bn_inference" / "bn_graph_inference_overlay_pid-77.png")

    cfg = WebInferenceConfig(requests_root=str(requests_root))

    def fake_run_upload_inference(*, csv_uploads, image_uploads, config, person_id):
        return {
            "person_id": "pid-77",
            "diagnosis": {
                "alzheimers_yes_no": "yes",
                "alzheimers_binary": 1,
                "source": "first_tabular_model",
            },
            "model_predictions": [],
            "csv_model_trace": [],
            "image_model_trace": [],
            "explanatory_images": {"bn_overlay_png": img_rel},
        }

    monkeypatch.setattr(api, "run_upload_inference", fake_run_upload_inference)
    app = api.build_app(cfg)
    client = TestClient(app)

    files = [("csv", ("a.csv", b"x,y\n1,2\n", "text/csv"))]
    resp = client.post("/infer/upload", files=files)

    assert resp.status_code == 200
    body = resp.json()
    url = body["explanatory_images"]["bn_overlay_png"]
    assert url.startswith("http://testserver/infer/artifacts/")
    assert url.endswith(f"/{req_id}/bn_overlay_png")


def test_infer_upload_maps_image_model_trace_input_images_to_absolute_urls(monkeypatch, tmp_path):
    requests_root = tmp_path / "web_requests"
    req_id = "req_20260305T000000Z_imgtrace"
    rel_input = f"artifacts/web_requests/{req_id}/inputs/img1_scan.jpg"
    _write_png(
        requests_root / req_id / "inputs" / "img1_scan.jpg",
        b"\xff\xd8\xff\xe0fakejpeg",
    )

    cfg = WebInferenceConfig(requests_root=str(requests_root))

    def fake_run_upload_inference(*, csv_uploads, image_uploads, config, person_id):
        return {
            "person_id": "pid-77",
            "diagnosis": {
                "alzheimers_yes_no": "yes",
                "alzheimers_binary": 1,
                "source": "first_tabular_model",
            },
            "model_predictions": [],
            "csv_model_trace": [],
            "image_model_trace": [
                {
                    "input_image": rel_input,
                    "predictions": [
                        {
                            "model_slug": "alzheimer_mri_4_classes_dataset",
                            "pred_label": 1,
                        }
                    ],
                }
            ],
            "explanatory_images": {},
        }

    monkeypatch.setattr(api, "run_upload_inference", fake_run_upload_inference)
    app = api.build_app(cfg)
    client = TestClient(app)

    files = [("img", ("scan.jpg", b"fakeimg1", "image/jpeg"))]
    resp = client.post("/infer/upload", files=files)

    assert resp.status_code == 200
    body = resp.json()
    url = body["image_model_trace"][0]["input_image"]
    assert url.startswith("http://testserver/infer/inputs/")
    assert url.endswith(f"/{req_id}/inputs/img1_scan.jpg")


def test_infer_upload_maps_csv_model_trace_input_csvs_to_absolute_urls(monkeypatch, tmp_path):
    requests_root = tmp_path / "web_requests"
    req_id = "req_20260305T000000Z_csvtrace"
    rel_input = f"artifacts/web_requests/{req_id}/inputs/csv1_normalized.csv"
    csv_path = requests_root / req_id / "inputs" / "csv1_normalized.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.write_text("x,y\n1,2\n", encoding="utf-8")

    cfg = WebInferenceConfig(requests_root=str(requests_root))

    def fake_run_upload_inference(*, csv_uploads, image_uploads, config, person_id):
        return {
            "person_id": "pid-77",
            "diagnosis": {
                "alzheimers_yes_no": "yes",
                "alzheimers_binary": 1,
                "source": "first_tabular_model",
            },
            "model_predictions": [],
            "csv_model_trace": [
                {
                    "input_csv": rel_input,
                    "predictions": [
                        {
                            "model_slug": "alzheimer_s_disease_dataset",
                            "pred_label": 1,
                        }
                    ],
                }
            ],
            "image_model_trace": [],
            "explanatory_images": {},
        }

    monkeypatch.setattr(api, "run_upload_inference", fake_run_upload_inference)
    app = api.build_app(cfg)
    client = TestClient(app)

    files = [("csv", ("clinical.csv", b"x,y\n1,2\n", "text/csv"))]
    resp = client.post("/infer/upload", files=files)

    assert resp.status_code == 200
    body = resp.json()
    url = body["csv_model_trace"][0]["input_csv"]
    assert url.startswith("http://testserver/infer/inputs/")
    assert url.endswith(f"/{req_id}/inputs/csv1_normalized.csv")


def test_get_explanatory_image_returns_png_for_allowed_key(tmp_path):
    requests_root = tmp_path / "web_requests"
    req_id = "req_20260305T000000Z_feedcafe"
    png_path = requests_root / req_id / "artifacts" / "bn_inference" / "bn_graph_inference_overlay_pid-77.png"
    png_bytes = _write_png(png_path, b"\x89PNG\r\n\x1a\nfixture")

    _seed_request_summary(
        requests_root=requests_root,
        request_id=req_id,
        image_map={
            "bn_overlay_png": f"artifacts/web_requests/{req_id}/artifacts/bn_inference/{png_path.name}",
        },
    )

    app = api.build_app(WebInferenceConfig(requests_root=str(requests_root)))
    client = TestClient(app)

    resp = client.get(f"/infer/artifacts/{req_id}/bn_overlay_png")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("image/png")
    assert resp.content == png_bytes


def test_get_uploaded_input_image_returns_request_staged_file(tmp_path):
    requests_root = tmp_path / "web_requests"
    req_id = "req_20260305T000000Z_inputfeed"
    input_path = requests_root / req_id / "inputs" / "img1_scan.jpg"
    input_bytes = _write_png(input_path, b"\xff\xd8\xff\xe0fakejpeg")

    app = api.build_app(WebInferenceConfig(requests_root=str(requests_root)))
    client = TestClient(app)

    resp = client.get(f"/infer/inputs/{req_id}/inputs/img1_scan.jpg")
    assert resp.status_code == 200
    assert resp.content == input_bytes


def test_get_uploaded_input_image_rejects_paths_outside_inputs(tmp_path):
    requests_root = tmp_path / "web_requests"
    req_id = "req_20260305T000000Z_inputoops"
    _write_png(requests_root / req_id / "artifacts" / "x.png")

    app = api.build_app(WebInferenceConfig(requests_root=str(requests_root)))
    client = TestClient(app)

    resp = client.get(f"/infer/inputs/{req_id}/artifacts/x.png")
    assert resp.status_code == 404
    assert "not found" in resp.json()["detail"].lower()


def test_get_explanatory_image_rejects_unknown_key(tmp_path):
    requests_root = tmp_path / "web_requests"
    req_id = "req_20260305T000000Z_badbeef"
    _seed_request_summary(
        requests_root=requests_root,
        request_id=req_id,
        image_map={},
    )

    app = api.build_app(WebInferenceConfig(requests_root=str(requests_root)))
    client = TestClient(app)

    resp = client.get(f"/infer/artifacts/{req_id}/not_allowed")
    assert resp.status_code == 404
    assert "not found" in resp.json()["detail"].lower()


def test_get_explanatory_image_rejects_invalid_request_id(tmp_path):
    requests_root = tmp_path / "web_requests"
    app = api.build_app(WebInferenceConfig(requests_root=str(requests_root)))
    client = TestClient(app)

    resp = client.get("/infer/artifacts/invalid-id/bn_overlay_png")
    assert resp.status_code == 400
    assert "Invalid request_id" in resp.json()["detail"]


def test_get_explanatory_image_rejects_summary_path_for_other_request_id(tmp_path):
    requests_root = tmp_path / "web_requests"
    req_id = "req_20260305T000000Z_11111111"
    other_req_id = "req_20260305T000000Z_22222222"

    _seed_request_summary(
        requests_root=requests_root,
        request_id=req_id,
        image_map={
            "bn_overlay_png": f"artifacts/web_requests/{other_req_id}/artifacts/bn_inference/bn_graph_inference_overlay_pid-77.png",
        },
    )

    app = api.build_app(WebInferenceConfig(requests_root=str(requests_root)))
    client = TestClient(app)

    resp = client.get(f"/infer/artifacts/{req_id}/bn_overlay_png")
    assert resp.status_code == 400
    assert "request_id" in resp.json()["detail"].lower()


def test_get_explanatory_image_returns_cvar_distribution_png(tmp_path):
    requests_root = tmp_path / "web_requests"
    req_id = "req_20260305T000000Z_cafebabe"
    png_path = requests_root / req_id / "artifacts" / "cvar" / "confidence" / "cvar_distribution_global.png"
    png_bytes = _write_png(png_path, b"\x89PNG\r\n\x1a\ncvarglobal")

    _seed_request_summary(
        requests_root=requests_root,
        request_id=req_id,
        image_map={
            "cvar_distribution_png": f"artifacts/web_requests/{req_id}/artifacts/cvar/confidence/{png_path.name}",
        },
    )

    app = api.build_app(WebInferenceConfig(requests_root=str(requests_root)))
    client = TestClient(app)

    resp = client.get(f"/infer/artifacts/{req_id}/cvar_distribution_png")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("image/png")
    assert resp.content == png_bytes
