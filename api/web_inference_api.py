#!/usr/bin/env python3
from __future__ import annotations
from fastapi.middleware.cors import CORSMiddleware

import argparse
import json
import mimetypes
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from starlette.datastructures import UploadFile as StarletteUploadFile

from pipeline.web_inference_orchestrator import NamedUpload, WebInferenceConfig, run_upload_inference
from shared.path_policy import resolve_output_dir


_EXPLANATORY_IMAGE_KEYS = {
    "bn_overlay_png",
    "bn_structure_png",
    "association_heatmap_png",
    "cvar_distribution_png",
    "cvar_by_model_png",
}


def _extract_request_parts_from_path(raw_path: str) -> Optional[tuple[str, Path]]:
    p = Path(str(raw_path).strip())
    parts = p.parts
    for i, part in enumerate(parts):
        if part == "web_requests" and (i + 1) < len(parts):
            request_id = parts[i + 1]
            rel = Path(*parts[i + 2 :]) if (i + 2) < len(parts) else Path()
            return request_id, rel
    return None


def _validate_request_id(request_id: str) -> str:
    text = str(request_id).strip()
    if not text:
        raise ValueError("request_id is required")
    if "/" in text or "\\" in text or ".." in text:
        raise ValueError("Invalid request_id")
    if not text.startswith("req_"):
        raise ValueError("Invalid request_id")
    return text


def _validate_image_key(image_key: str) -> str:
    key = str(image_key).strip()
    if key not in _EXPLANATORY_IMAGE_KEYS:
        raise FileNotFoundError("Unknown explanatory image key")
    return key


def _validate_request_rel_path(raw_path: str) -> Path:
    text = str(raw_path).strip()
    if not text:
        raise ValueError("Relative request path is required")

    rel = Path(text)
    if rel.is_absolute():
        raise ValueError("Relative request path must not be absolute")
    if any(part in {"..", ""} for part in rel.parts):
        raise ValueError("Invalid relative request path")
    return rel


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except Exception:
        return False


def _guess_media_type(path: Path) -> str:
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


def _map_explanatory_images_to_absolute_urls(
    result: Dict[str, Any],
    *,
    request: Request,
) -> Dict[str, Any]:
    out = dict(result)
    images = out.get("explanatory_images")
    if not isinstance(images, dict):
        return out

    mapped: Dict[str, Any] = {}
    for key, raw in images.items():
        if key in _EXPLANATORY_IMAGE_KEYS and isinstance(raw, str) and raw.strip():
            request_parts = _extract_request_parts_from_path(raw)
            if request_parts is not None:
                request_id, _ = request_parts
                url = request.url_for(
                    "get_explanatory_image",
                    request_id=request_id,
                    image_key=key,
                )
                mapped[key] = str(url)
                continue
        mapped[key] = raw

    out["explanatory_images"] = mapped
    return out


def _map_image_model_trace_to_absolute_urls(
    result: Dict[str, Any],
    *,
    request: Request,
) -> Dict[str, Any]:
    out = dict(result)
    raw_trace = out.get("image_model_trace")
    if not isinstance(raw_trace, list):
        return out

    mapped_trace: List[Dict[str, Any]] = []
    for item in raw_trace:
        if not isinstance(item, dict):
            mapped_trace.append(item)
            continue

        mapped_item = dict(item)
        raw_input = mapped_item.get("input_image")
        request_parts = (
            _extract_request_parts_from_path(raw_input)
            if isinstance(raw_input, str) and raw_input.strip()
            else None
        )
        if request_parts is not None:
            request_id, rel_path = request_parts
            if rel_path.parts and rel_path.parts[0] == "inputs":
                mapped_item["input_image"] = str(
                    request.url_for(
                        "get_uploaded_input_file",
                        request_id=request_id,
                        input_rel_path=rel_path.as_posix(),
                    )
                )

        mapped_trace.append(mapped_item)

    out["image_model_trace"] = mapped_trace
    return out


def _map_csv_model_trace_to_absolute_urls(
    result: Dict[str, Any],
    *,
    request: Request,
) -> Dict[str, Any]:
    out = dict(result)
    raw_trace = out.get("csv_model_trace")
    if not isinstance(raw_trace, list):
        return out

    mapped_trace: List[Dict[str, Any]] = []
    for item in raw_trace:
        if not isinstance(item, dict):
            mapped_trace.append(item)
            continue

        mapped_item = dict(item)
        raw_input = mapped_item.get("input_csv")
        request_parts = (
            _extract_request_parts_from_path(raw_input)
            if isinstance(raw_input, str) and raw_input.strip()
            else None
        )
        if request_parts is not None:
            request_id, rel_path = request_parts
            if rel_path.parts and rel_path.parts[0] == "inputs":
                mapped_item["input_csv"] = str(
                    request.url_for(
                        "get_uploaded_input_file",
                        request_id=request_id,
                        input_rel_path=rel_path.as_posix(),
                    )
                )

        mapped_trace.append(mapped_item)

    out["csv_model_trace"] = mapped_trace
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Web upload inference API (single-person, pretrained models).")
    p.add_argument("--host", default="127.0.0.1", help="Bind host.")
    p.add_argument("--port", type=int, default=8000, help="Bind port.")
    p.add_argument(
        "--python",
        default=(sys.executable or "python"),
        help="Python executable used for subprocess scripts (defaults to current interpreter).",
    )
    p.add_argument("--models_dir", default="models", help="Pretrained models root.")
    p.add_argument("--bn_model", default="artifacts/bn/bn_model.pkl", help="Pretrained BN model pickle.")
    p.add_argument(
        "--bn_reference_csv",
        default="artifacts/csv/person_models_wide.csv",
        help="Reference CSV used for BN evidence discretization.",
    )
    p.add_argument(
        "--requests_root",
        default="artifacts/web_requests",
        help="Root directory where request-scoped outputs are written.",
    )
    return p.parse_args()


def build_app(cfg: WebInferenceConfig) -> FastAPI:
    app = FastAPI(title="Web Upload Inference API", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    requests_root = resolve_output_dir(cfg.requests_root, default_rel="artifacts/web_requests")

    def _is_upload_file_obj(v: Any) -> bool:
        if isinstance(v, StarletteUploadFile):
            return True
        return hasattr(v, "filename") and callable(getattr(v, "read", None))

    def _resolve_explanatory_image_path(request_id: str, image_key: str) -> Path:
        req_id = _validate_request_id(request_id)
        key = _validate_image_key(image_key)

        request_dir = (requests_root / req_id).resolve()
        if not request_dir.exists() or not request_dir.is_dir():
            raise FileNotFoundError("request_id not found")
        if not _is_within(request_dir, requests_root):
            raise ValueError("Resolved request directory escaped requests root")

        summary_json = request_dir / "result_summary.json"
        if not summary_json.exists():
            raise FileNotFoundError("result summary not found")

        payload = json.loads(summary_json.read_text(encoding="utf-8"))
        images = payload.get("explanatory_images", {}) if isinstance(payload, dict) else {}
        raw = images.get(key) if isinstance(images, dict) else None
        if not isinstance(raw, str) or not raw.strip():
            raise FileNotFoundError("image path missing from request summary")

        raw_parts = Path(raw).parts
        idx = -1
        for i, part in enumerate(raw_parts):
            if part == "web_requests" and (i + 1) < len(raw_parts) and raw_parts[i + 1] == req_id:
                idx = i
                break
        if idx < 0:
            raise ValueError("Image path does not belong to requested request_id")

        rel_from_request = Path(*raw_parts[idx + 2 :])
        target = (request_dir / rel_from_request).resolve()
        if not _is_within(target, request_dir):
            raise ValueError("Resolved path escaped request directory")
        if not target.exists() or not target.is_file():
            raise FileNotFoundError("image not found")
        return target

    def _resolve_request_scoped_file(request_id: str, rel_path: str) -> Path:
        req_id = _validate_request_id(request_id)
        rel = _validate_request_rel_path(rel_path)

        request_dir = (requests_root / req_id).resolve()
        if not request_dir.exists() or not request_dir.is_dir():
            raise FileNotFoundError("request_id not found")
        if not _is_within(request_dir, requests_root):
            raise ValueError("Resolved request directory escaped requests root")

        target = (request_dir / rel).resolve()
        if not _is_within(target, request_dir):
            raise ValueError("Resolved path escaped request directory")
        if not target.exists() or not target.is_file():
            raise FileNotFoundError("request-scoped file not found")
        return target

    async def _collect_named_uploads(request: Request) -> tuple[List[NamedUpload], List[NamedUpload], Optional[str]]:
        form = await request.form()

        csv_uploads: List[NamedUpload] = []
        image_uploads: List[NamedUpload] = []
        person_id_value: Optional[str] = None

        for key in form.keys():
            vals = form.getlist(key)
            for v in vals:
                if _is_upload_file_obj(v):
                    payload = await v.read()
                    name = v.filename or f"{key}.bin"
                    up = NamedUpload(field_name=key, filename=name, payload=payload)
                    lk = key.lower()
                    if lk.startswith("csv"):
                        csv_uploads.append(up)
                    elif lk.startswith("img") or lk.startswith("image"):
                        image_uploads.append(up)
                else:
                    if key == "person_id" and person_id_value is None:
                        text = str(v).strip()
                        if text:
                            person_id_value = text

        if not csv_uploads:
            for fixed in ["csv1", "csv2"]:
                val = form.get(fixed)
                if _is_upload_file_obj(val):
                    payload = await val.read()
                    csv_uploads.append(NamedUpload(field_name=fixed, filename=val.filename or f"{fixed}.csv", payload=payload))

        if not image_uploads:
            for fixed in ["img1", "img2"]:
                val = form.get(fixed)
                if _is_upload_file_obj(val):
                    payload = await val.read()
                    image_uploads.append(NamedUpload(field_name=fixed, filename=val.filename or f"{fixed}.bin", payload=payload))

        return csv_uploads, image_uploads, person_id_value

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {"status": "ok", "config": asdict(cfg)}

    @app.get("/infer/artifacts/{request_id}/{image_key}", name="get_explanatory_image")
    def get_explanatory_image(request_id: str, image_key: str) -> FileResponse:
        try:
            img = _resolve_explanatory_image_path(request_id=request_id, image_key=image_key)
            return FileResponse(
                path=str(img),
                media_type=_guess_media_type(img),
                filename=img.name,
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Requested explanatory image was not found")

    @app.get(
        "/infer/inputs/{request_id}/{input_rel_path:path}",
        name="get_uploaded_input_file",
    )
    def get_uploaded_input_file(request_id: str, input_rel_path: str) -> FileResponse:
        try:
            rel = _validate_request_rel_path(input_rel_path)
            if not rel.parts or rel.parts[0] != "inputs":
                raise FileNotFoundError("Requested input file was not found")

            img = _resolve_request_scoped_file(request_id=request_id, rel_path=rel.as_posix())
            return FileResponse(
                path=str(img),
                media_type=_guess_media_type(img),
                filename=img.name,
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Requested input file was not found")

    @app.post("/infer/upload")
    async def infer_upload(request: Request) -> Dict[str, Any]:
        try:
            csv_uploads, image_uploads, person_id = await _collect_named_uploads(request)

            if not csv_uploads and not image_uploads:
                raise ValueError(
                    "No uploads received. Provide one or more CSV files (fields starting with 'csv') "
                    "and/or one or more image files (fields starting with 'img' or 'image')."
                )

            result = run_upload_inference(
                csv_uploads=csv_uploads,
                image_uploads=image_uploads,
                config=cfg,
                person_id=(person_id.strip() if person_id else None),
            )
            result = _map_explanatory_images_to_absolute_urls(result, request=request)
            result = _map_image_model_trace_to_absolute_urls(result, request=request)
            result = _map_csv_model_trace_to_absolute_urls(result, request=request)
            return result
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except RuntimeError as e:
            raise HTTPException(status_code=500, detail=str(e)) from e
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Unhandled server error: {e}") from e

    return app


def main() -> None:
    args = parse_args()
    cfg = WebInferenceConfig(
        python_exe=args.python,
        models_dir=args.models_dir,
        bn_model=args.bn_model,
        bn_reference_csv=args.bn_reference_csv,
        requests_root=args.requests_root,
    )
    app = build_app(cfg)
    uvicorn.run(app, host=args.host, port=int(args.port))


if __name__ == "__main__":
    main()

