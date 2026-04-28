import json
import sys

import pytest

import api.web_inference_cli as cli


def _diagnosis_result(label: str) -> dict:
    return {
        "person_id": "p-123",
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


def test_cli_main_writes_json_and_forwards_inputs(monkeypatch, tmp_path, capsys):
    out_json = tmp_path / "cli_result.json"

    captured = {}
    fake_result = _diagnosis_result("yes")

    def fake_run_upload_inference_from_paths(*, csv_paths, image_paths, config, person_id):
        captured["csv_paths"] = list(csv_paths)
        captured["image_paths"] = list(image_paths)
        captured["config"] = config
        captured["person_id"] = person_id
        return fake_result

    monkeypatch.setattr(cli, "run_upload_inference_from_paths", fake_run_upload_inference_from_paths)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "web_inference_cli.py",
            "--csv",
            "test/cases/no_csv1.csv",
            "--img",
            "test/img1.jpg",
            "--csv1",
            "test/cases/no_csv2.csv",
            "--img2",
            "test/img2.jpg",
            "--person_id",
            "p-123",
            "--python",
            "C:/fake/python.exe",
            "--models_dir",
            "models",
            "--bn_model",
            "artifacts/bn/bn_model.pkl",
            "--bn_reference_csv",
            "artifacts/csv/person_models_wide.csv",
            "--requests_root",
            "artifacts/web_requests",
            "--json_out",
            str(out_json),
        ],
    )

    cli.main()

    assert captured["csv_paths"] == ["test/cases/no_csv1.csv", "test/cases/no_csv2.csv"]
    assert captured["image_paths"] == ["test/img1.jpg", "test/img2.jpg"]
    assert captured["person_id"] == "p-123"
    assert captured["config"].python_exe == "C:/fake/python.exe"
    assert captured["config"].models_dir == "models"

    assert out_json.exists()
    on_disk = json.loads(out_json.read_text(encoding="utf-8"))
    assert on_disk == fake_result

    stdout = capsys.readouterr().out
    assert '"alzheimers_yes_no": "yes"' in stdout


def test_cli_requires_at_least_one_input(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["web_inference_cli.py"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert "Provide at least one --csv or --img input" in str(exc.value)


def test_cli_explicit_no_response_from_models(monkeypatch, tmp_path):
    out_json = tmp_path / "cli_no.json"

    def fake_run_upload_inference_from_paths(*, csv_paths, image_paths, config, person_id):
        return _diagnosis_result("no")

    monkeypatch.setattr(cli, "run_upload_inference_from_paths", fake_run_upload_inference_from_paths)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "web_inference_cli.py",
            "--csv",
            "test/cases/no_csv1.csv",
            "--csv",
            "test/cases/no_csv2.csv",
            "--img",
            "test/img1.jpg",
            "--img",
            "test/img2.jpg",
            "--json_out",
            str(out_json),
        ],
    )

    cli.main()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["diagnosis"]["alzheimers_yes_no"] == "no"
    assert payload["diagnosis"]["alzheimers_binary"] == 0


def test_cli_explicit_yes_response_from_models(monkeypatch, tmp_path):
    out_json = tmp_path / "cli_yes.json"

    def fake_run_upload_inference_from_paths(*, csv_paths, image_paths, config, person_id):
        return _diagnosis_result("yes")

    monkeypatch.setattr(cli, "run_upload_inference_from_paths", fake_run_upload_inference_from_paths)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "web_inference_cli.py",
            "--csv",
            "test/cases/yes_csv1.csv",
            "--csv",
            "test/cases/yes_csv2.csv",
            "--img",
            "test/img1.jpg",
            "--img",
            "test/img2.jpg",
            "--json_out",
            str(out_json),
        ],
    )

    cli.main()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["diagnosis"]["alzheimers_yes_no"] == "yes"
    assert payload["diagnosis"]["alzheimers_binary"] == 1


def test_cli_legacy_only_arguments(monkeypatch, tmp_path):
    out_json = tmp_path / "cli_legacy.json"
    captured: dict = {}

    def fake_run_upload_inference_from_paths(*, csv_paths, image_paths, config, person_id):
        captured["csv_paths"] = list(csv_paths)
        captured["image_paths"] = list(image_paths)
        captured["person_id"] = person_id
        return _diagnosis_result("no")

    monkeypatch.setattr(cli, "run_upload_inference_from_paths", fake_run_upload_inference_from_paths)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "web_inference_cli.py",
            "--csv1",
            "test/cases/no_csv1.csv",
            "--csv2",
            "test/cases/no_csv2.csv",
            "--img1",
            "test/img1.jpg",
            "--img2",
            "test/img2.jpg",
            "--json_out",
            str(out_json),
        ],
    )

    cli.main()
    assert captured["csv_paths"] == ["test/cases/no_csv1.csv", "test/cases/no_csv2.csv"]
    assert captured["image_paths"] == ["test/img1.jpg", "test/img2.jpg"]
    assert captured["person_id"] is None


def test_cli_blank_person_id_is_normalized_to_none(monkeypatch, tmp_path):
    out_json = tmp_path / "cli_blank_person_id.json"
    captured: dict = {}

    def fake_run_upload_inference_from_paths(*, csv_paths, image_paths, config, person_id):
        captured["person_id"] = person_id
        return _diagnosis_result("yes")

    monkeypatch.setattr(cli, "run_upload_inference_from_paths", fake_run_upload_inference_from_paths)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "web_inference_cli.py",
            "--csv",
            "test/cases/yes_csv1.csv",
            "--img",
            "test/img1.jpg",
            "--person_id",
            "   ",
            "--json_out",
            str(out_json),
        ],
    )

    cli.main()
    assert captured["person_id"] is None

