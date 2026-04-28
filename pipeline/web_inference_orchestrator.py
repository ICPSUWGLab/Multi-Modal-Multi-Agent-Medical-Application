#!/usr/bin/env python3
from __future__ import annotations

import json
import subprocess
import sys
import uuid
import warnings
import zipfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import pandas as pd

try:
    from sklearn.exceptions import InconsistentVersionWarning
except Exception:
    InconsistentVersionWarning = None

from shared.artifact_contracts import (
    CVAR_GLOBAL_PLOT_PNG,
    CVAR_MODEL_PLOT_PNG,
    CVAR_SUMMARY_CSV,
    CVAR_SUMMARY_JSON,
    PERSON_MANIFEST_CSV,
    PERSON_MODEL_INFERENCE_JSON,
    PERSON_MODELS_WIDE_CSV,
    PERSON_PREFIX_MAP_JSON,
)
from shared.path_policy import resolve_existing_path, resolve_output_dir, to_portable
from shared.sklearn_compat import ensure_sklearn_pickle_compat


ensure_sklearn_pickle_compat()


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
TABULAR_MODEL_EXTS = {".pkl", ".joblib"}
IMAGE_MODEL_EXTS = {".pt", ".pth"}
CSV1_SLUG = "alzheimer_s_disease_dataset"
CSV2_SLUG = "alzheimers_prediction_dataset_global"
IMG1_SLUG = "alzheimer_mri_4_classes_dataset"
IMG2_SLUG = "alzheimer_s_disease_multiclass_images_dataset"
DEFAULT_REQUESTS_ROOT = "artifacts/web_requests"
_YES_LABEL_TOKENS = {"1", "yes", "y", "true", "positive", "pos"}
_NO_LABEL_TOKENS = {"0", "no", "n", "false", "negative", "neg"}


@dataclass
class WebInferenceConfig:
    python_exe: str = field(default_factory=lambda: sys.executable or "python")
    models_dir: str = "models"
    bn_model: str = "artifacts/bn/bn_model.pkl"
    bn_reference_csv: str = f"artifacts/csv/{PERSON_MODELS_WIDE_CSV}"
    requests_root: str = DEFAULT_REQUESTS_ROOT


@dataclass
class NamedUpload:
    field_name: str
    filename: str
    payload: bytes


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _new_request_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"req_{stamp}_{uuid.uuid4().hex[:8]}"


def _safe_name(name: str, fallback: str) -> str:
    text = (name or "").strip()
    if not text:
        text = fallback
    return "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in text)


def _safe_slug(name: str, fallback: str) -> str:
    text = (name or "").strip().lower()
    if not text:
        text = fallback
    slug = "".join(ch if ch.isalnum() else "_" for ch in text).strip("_")
    slug = "_".join([p for p in slug.split("_") if p])
    return slug or fallback


def _guess_slug_from_model_path(path: Path) -> str:
    return _safe_slug(path.stem.replace("_full", ""), "model")


def _expected_input_cols(pipe: Any) -> Optional[set[str]]:
    try:
        if hasattr(pipe, "feature_names_in_"):
            return set(map(str, getattr(pipe, "feature_names_in_")))
        if hasattr(pipe, "named_steps"):
            for step in getattr(pipe, "named_steps").values():
                if hasattr(step, "feature_names_in_"):
                    return set(map(str, getattr(step, "feature_names_in_")))
    except Exception:
        pass
    return None


def _discover_model_catalog(models_dir: str) -> Dict[str, Dict[str, Path]]:
    root = resolve_existing_path(models_dir, must_exist=True)

    model_files: List[Path] = []
    for pth in root.iterdir():
        if pth.is_file() and pth.suffix.lower() in (TABULAR_MODEL_EXTS | IMAGE_MODEL_EXTS):
            model_files.append(pth)
    for sub in root.iterdir():
        if not sub.is_dir():
            continue
        for pth in sub.iterdir():
            if pth.is_file() and pth.suffix.lower() in (TABULAR_MODEL_EXTS | IMAGE_MODEL_EXTS):
                model_files.append(pth)

    seen: set[Path] = set()
    uniq: List[Path] = []
    for pth in model_files:
        rp = pth.resolve()
        if rp in seen:
            continue
        seen.add(rp)
        uniq.append(pth)

    tabular: Dict[str, Path] = {}
    image: Dict[str, Path] = {}
    for pth in uniq:
        slug = _guess_slug_from_model_path(pth)
        ext = pth.suffix.lower()
        if ext in TABULAR_MODEL_EXTS:
            tabular.setdefault(slug, pth)
        elif ext in IMAGE_MODEL_EXTS:
            image.setdefault(slug, pth)

    return {
        "tabular": {k: tabular[k] for k in sorted(tabular.keys())},
        "image": {k: image[k] for k in sorted(image.keys())},
    }


def _load_tabular_expected_by_slug(tabular_models: Dict[str, Path]) -> Dict[str, set[str]]:
    out: Dict[str, set[str]] = {}
    for slug, path in tabular_models.items():
        try:
            with warnings.catch_warnings():
                if InconsistentVersionWarning is not None:
                    warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
                else:
                    warnings.filterwarnings(
                        "ignore",
                        message=r"Trying to unpickle estimator .* from version .* when using version .*",
                        category=UserWarning,
                    )
                pipe = joblib.load(path)
            cols = _expected_input_cols(pipe)
            if cols:
                out[slug] = set(map(str, cols))
        except Exception:
            continue
    return out


def _portable_rel(path: Path) -> str:
    p = path.resolve()
    cwd = Path.cwd().resolve()
    try:
        rel = p.relative_to(cwd)
        return to_portable(rel)
    except Exception:
        return to_portable(p)


def _write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(payload)


def _read_single_row_csv(path: Path, *, label: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
    except Exception as e:
        raise ValueError(f"Failed to parse {label} as CSV: {e}") from e
    if df.shape[0] != 1:
        raise ValueError(f"{label} must contain exactly 1 row; found {df.shape[0]} row(s).")
    return df


def _extract_first_nonempty_id(df: pd.DataFrame) -> Optional[str]:
    candidates = ["person_id", "PersonID", "PatientID", "patient_id", "id"]
    for col in candidates:
        if col not in df.columns:
            continue
        raw = df.iloc[0][col]
        if pd.notna(raw):
            text = str(raw).strip()
            if text:
                return text
    return None


def _resolve_person_id(
    csv1_df: pd.DataFrame,
    csv2_df: pd.DataFrame,
    *,
    explicit_person_id: Optional[str],
) -> str:
    if explicit_person_id and str(explicit_person_id).strip():
        return str(explicit_person_id).strip()

    id1 = _extract_first_nonempty_id(csv1_df)
    id2 = _extract_first_nonempty_id(csv2_df)

    if id1 and id2 and id1 != id2:
        raise ValueError(
            f"csv1 and csv2 person identifiers do not match (csv1={id1!r}, csv2={id2!r})."
        )
    if id1:
        return id1
    if id2:
        return id2
    return f"upload_{uuid.uuid4().hex[:8]}"


def _resolve_person_id_many(
    csv_dfs: Sequence[pd.DataFrame],
    *,
    explicit_person_id: Optional[str],
) -> str:
    if explicit_person_id and str(explicit_person_id).strip():
        return str(explicit_person_id).strip()

    ids = [x for x in (_extract_first_nonempty_id(df) for df in csv_dfs) if x]
    uniq = sorted(set(ids))
    if len(uniq) > 1:
        raise ValueError(f"CSV person identifiers do not match across uploads: {uniq}")
    if len(uniq) == 1:
        return uniq[0]
    return f"upload_{uuid.uuid4().hex[:8]}"


def _normalize_key(df: pd.DataFrame, *, person_id: str) -> Tuple[pd.DataFrame, str, str]:
    candidates = ["PatientID", "person_id", "PersonID", "patient_id", "id"]
    for col in candidates:
        if col not in df.columns:
            continue
        raw = df.iloc[0][col]
        if pd.notna(raw):
            text = str(raw).strip()
            if text:
                return df, col, text

    out = df.copy()
    out["PatientID"] = person_id
    return out, "PatientID", person_id


def _extract_first_image_from_zip(zip_path: Path, out_dir: Path, *, label: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_name = member.filename
            if not member_name:
                continue
            target = (out_dir / member_name).resolve()
            if not str(target).startswith(str(out_dir.resolve())):
                raise ValueError(f"{label} contains unsafe ZIP entry path: {member_name}")
            zf.extract(member, out_dir)

    images = sorted([p for p in out_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
    if not images:
        raise ValueError(f"{label} ZIP does not contain any image file ({sorted(IMAGE_EXTS)}).")
    return images[0]


def _stage_image_input(
    *,
    field_name: str,
    filename: str,
    payload: bytes,
    inputs_dir: Path,
) -> Path:
    safe = _safe_name(filename, f"{field_name}.bin")
    staged = inputs_dir / f"{field_name}_{safe}"
    _write_bytes(staged, payload)

    ext = staged.suffix.lower()
    if ext == ".zip":
        return _extract_first_image_from_zip(staged, inputs_dir / f"{field_name}_unzipped", label=field_name)

    if ext not in IMAGE_EXTS:
        raise ValueError(
            f"{field_name} must be an image file or ZIP of images. Received '{filename}' with suffix '{ext}'."
        )
    return staged


def _stage_csv_input(
    *,
    field_name: str,
    filename: str,
    payload: bytes,
    inputs_dir: Path,
) -> Path:
    safe = _safe_name(filename, f"{field_name}.csv")
    staged = inputs_dir / f"{field_name}_{safe}"
    _write_bytes(staged, payload)
    return staged


def _score_tabular_upload_for_slug(
    *,
    upload_path: Path,
    expected_cols_by_slug: Dict[str, set[str]],
    key_col_hint: str,
) -> Tuple[Optional[str], int, Optional[str], Optional[str]]:
    """Return (best_slug, score, key_col, key_val) for one CSV upload."""
    df = _read_single_row_csv(upload_path, label=upload_path.name)
    cols = set(map(str, df.columns))

    best_slug: Optional[str] = None
    best_score = -1
    for slug, exp in expected_cols_by_slug.items():
        if not exp:
            continue
        overlap = len(exp.intersection(cols))
        if overlap > best_score:
            best_score = overlap
            best_slug = slug

    key_col: Optional[str] = None
    key_val: Optional[str] = None

    for cand in [key_col_hint, "PatientID", "person_id", "PersonID", "patient_id", "id"]:
        if cand in df.columns:
            raw = df.iloc[0][cand]
            if pd.notna(raw) and str(raw).strip():
                key_col = cand
                key_val = str(raw).strip()
                break

    return best_slug, best_score, key_col, key_val


def _assign_csv_uploads_to_slugs(
    *,
    csv_upload_paths: Sequence[Path],
    tabular_slugs: Sequence[str],
    expected_cols_by_slug: Dict[str, set[str]],
    person_id: str,
) -> Dict[str, Dict[str, Any]]:
    if not tabular_slugs:
        return {}
    if not csv_upload_paths:
        return {}

    staged_info: List[Dict[str, Any]] = []
    for p in csv_upload_paths:
        best_slug, score, key_col, key_val = _score_tabular_upload_for_slug(
            upload_path=p,
            expected_cols_by_slug=expected_cols_by_slug,
            key_col_hint="PatientID",
        )
        staged_info.append(
            {
                "path": p,
                "best_slug": best_slug,
                "score": int(score),
                "key_col": key_col,
                "key_val": key_val,
            }
        )

    assigned: Dict[str, Dict[str, Any]] = {}
    used_paths: set[Path] = set()

    for slug in tabular_slugs:
        candidates = [x for x in staged_info if x["path"] not in used_paths and x["best_slug"] == slug]
        if candidates:
            chosen = sorted(candidates, key=lambda x: x["score"], reverse=True)[0]
        else:
            remaining = [x for x in staged_info if x["path"] not in used_paths]
            if remaining:
                chosen = sorted(remaining, key=lambda x: x["score"], reverse=True)[0]
            else:
                chosen = sorted(staged_info, key=lambda x: x["score"], reverse=True)[0]

        used_paths.add(chosen["path"])
        key_col = chosen["key_col"] or "PatientID"
        key_val = chosen["key_val"] or person_id

        df = _read_single_row_csv(chosen["path"], label=chosen["path"].name)
        if key_col not in df.columns or not key_val:
            df = df.copy()
            df["PatientID"] = person_id
            norm_path = chosen["path"].with_name(f"norm_{chosen['path'].name}")
            df.to_csv(norm_path, index=False)
            chosen_path = norm_path
            key_col = "PatientID"
            key_val = person_id
        else:
            chosen_path = chosen["path"]

        assigned[slug] = {
            "csv": chosen_path,
            "key_col": key_col,
            "key_val": key_val,
            "row_index": 0,
        }

    return assigned


def _assign_image_uploads_to_slugs(
    *,
    image_upload_paths: Sequence[Path],
    image_slugs: Sequence[str],
) -> Dict[str, List[Path]]:
    if not image_slugs:
        return {}
    if not image_upload_paths:
        return {}

    ordered = list(image_upload_paths)
    out: Dict[str, List[Path]] = {}
    for slug in image_slugs:
        out[slug] = list(ordered)
    return out


def _build_manifest_for_assignments(
    *,
    manifest_path: Path,
    person_id: str,
    tabular_assignments: Dict[str, Dict[str, Any]],
    image_assignments: Dict[str, List[Path]],
) -> None:
    row: Dict[str, Any] = {"person_id": person_id, "target": ""}

    for slug, info in tabular_assignments.items():
        base = f"tab__{slug}"
        row[f"{base}__csv"] = to_portable(Path(info["csv"]).resolve())
        row[f"{base}__key_col"] = str(info.get("key_col", "PatientID"))
        row[f"{base}__key_val"] = str(info.get("key_val", person_id))
        row[f"{base}__row_index"] = int(info.get("row_index", 0))

    for slug, paths in image_assignments.items():
        resolved = [to_portable(Path(p).resolve()) for p in paths]
        row[f"img__{slug}"] = ";".join(resolved)

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(manifest_path, index=False)


def _build_single_row_manifest(
    *,
    manifest_path: Path,
    person_id: str,
    csv1_path: Path,
    csv1_key_col: str,
    csv1_key_val: str,
    csv2_path: Path,
    csv2_key_col: str,
    csv2_key_val: str,
    img1_path: Path,
    img2_path: Path,
) -> None:
    row = {
        "person_id": person_id,
        "target": "",
        f"tab__{CSV1_SLUG}__csv": to_portable(csv1_path.resolve()),
        f"tab__{CSV1_SLUG}__key_col": csv1_key_col,
        f"tab__{CSV1_SLUG}__key_val": csv1_key_val,
        f"tab__{CSV1_SLUG}__row_index": 0,
        f"tab__{CSV2_SLUG}__csv": to_portable(csv2_path.resolve()),
        f"tab__{CSV2_SLUG}__key_col": csv2_key_col,
        f"tab__{CSV2_SLUG}__key_val": csv2_key_val,
        f"tab__{CSV2_SLUG}__row_index": 0,
        f"img__{IMG1_SLUG}": to_portable(img1_path.resolve()),
        f"img__{IMG2_SLUG}": to_portable(img2_path.resolve()),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(manifest_path, index=False)


def _run_pipeline_step(
    *,
    step_name: str,
    python_exe: str,
    script_path: str,
    script_args: list[str],
    logs_dir: Path,
) -> Path:
    resolved_script = resolve_existing_path(script_path, must_exist=True)
    cmd = [python_exe, str(resolved_script)] + [str(x) for x in script_args]

    proc = subprocess.run(cmd, capture_output=True, text=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / f"{step_name}.log"
    log_text = "\n".join(
        [
            f"step={step_name}",
            "command=" + " ".join(cmd),
            f"returncode={proc.returncode}",
            "--- STDOUT ---",
            proc.stdout or "",
            "--- STDERR ---",
            proc.stderr or "",
        ]
    )
    log_path.write_text(log_text, encoding="utf-8")

    if proc.returncode != 0:
        raise RuntimeError(
            f"Pipeline step '{step_name}' failed with exit code {proc.returncode}. See log: {_portable_rel(log_path)}"
        )
    return log_path


def _bundle_artifacts_dir(artifacts_dir: Path, bundle_zip_path: Path) -> None:
    bundle_zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(artifacts_dir.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=to_portable(p.relative_to(artifacts_dir.parent)))


def _existing_rel(path: Path) -> Optional[str]:
    if path.exists():
        return _portable_rel(path)
    return None


def _collect_artifacts(artifacts_root: Path, *, person_id: str) -> Dict[str, str]:
    out: Dict[str, str] = {}

    csv_dir = artifacts_root / "csv"
    cvar_dir = artifacts_root / "cvar" / "confidence"
    corr_dir = artifacts_root / "corr_matrix"
    bn_dir = artifacts_root / "bn_inference"

    candidates = {
        "person_manifest_csv": csv_dir / PERSON_MANIFEST_CSV,
        "person_models_wide_csv": csv_dir / PERSON_MODELS_WIDE_CSV,
        "person_prefix_map_json": csv_dir / PERSON_PREFIX_MAP_JSON,
        "person_model_inference_json": csv_dir / PERSON_MODEL_INFERENCE_JSON,
        "cvar_summary_csv": cvar_dir / CVAR_SUMMARY_CSV,
        "cvar_summary_json": cvar_dir / CVAR_SUMMARY_JSON,
        "cvar_distribution_png": cvar_dir / CVAR_GLOBAL_PLOT_PNG,
        "cvar_by_model_png": cvar_dir / CVAR_MODEL_PLOT_PNG,
        "association_matrix_csv": corr_dir / "association_matrix_all.csv",
        "association_heatmap_png": corr_dir / "heatmap_association_all.png",
        "bn_posteriors_csv": bn_dir / "bn_posteriors.csv",
        "bn_posteriors_json": bn_dir / "bn_posteriors.json",
        "bn_structure_png": bn_dir / "bn_graph_inference_structure.png",
        "bn_overlay_png": bn_dir / f"bn_graph_inference_overlay_{_safe_name(person_id, 'person')}.png",
    }

    for key, p in candidates.items():
        rel = _existing_rel(p)
        if rel is not None:
            out[key] = rel
    return out


def _collect_bn_inference_payload(bn_dir: Path, *, max_rows: int = 50) -> Dict[str, Any]:
    out_csv = bn_dir / "bn_posteriors.csv"
    if not out_csv.exists():
        return {"available": False, "row_count": 0, "rows": []}

    try:
        df = pd.read_csv(out_csv)
    except Exception as e:
        return {
            "available": False,
            "row_count": 0,
            "rows": [],
            "error": f"Failed to read bn_posteriors.csv: {e}",
        }

    rows = df.head(max(1, int(max_rows))).to_dict(orient="records")
    return {
        "available": True,
        "row_count": int(len(df)),
        "rows": rows,
    }


def _collect_model_inference_payload(
    csv_dir: Path,
    *,
    person_id: str,
    max_rows: int = 200,
) -> Dict[str, Any]:
    out_json = csv_dir / PERSON_MODEL_INFERENCE_JSON
    if not out_json.exists():
        return {"available": False, "row_count": 0, "rows": []}

    try:
        payload = json.loads(out_json.read_text(encoding="utf-8"))
    except Exception as e:
        return {
            "available": False,
            "row_count": 0,
            "rows": [],
            "error": f"Failed to read {PERSON_MODEL_INFERENCE_JSON}: {e}",
        }

    rows_raw: List[Any]
    if isinstance(payload, dict):
        maybe_rows = payload.get("rows")
        rows_raw = maybe_rows if isinstance(maybe_rows, list) else []
    elif isinstance(payload, list):
        rows_raw = payload
    else:
        rows_raw = []

    person_id_text = str(person_id)
    rows_filtered: List[Dict[str, Any]] = []
    for row in rows_raw:
        if not isinstance(row, dict):
            continue
        row_pid = row.get("person_id")
        if row_pid is not None and str(row_pid) != person_id_text:
            continue
        rows_filtered.append(row)

    max_take = max(1, int(max_rows))
    return {
        "available": True,
        "row_count": int(len(rows_filtered)),
        "rows": rows_filtered[:max_take],
        "truncated": bool(len(rows_filtered) > max_take),
    }


def _to_binary_label(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value if value in {0, 1} else None
    if isinstance(value, float):
        if pd.isna(value):
            return None
        if float(value).is_integer() and int(value) in {0, 1}:
            return int(value)
        return None

    text = str(value).strip().lower()
    if not text:
        return None

    if text in _YES_LABEL_TOKENS:
        return 1
    if text in _NO_LABEL_TOKENS:
        return 0

    try:
        f = float(text)
        if float(f).is_integer() and int(f) in {0, 1}:
            return int(f)
    except Exception:
        pass
    return None


def _yes_no_from_binary(value: Optional[int]) -> Optional[str]:
    if value == 1:
        return "yes"
    if value == 0:
        return "no"
    return None


def _derive_alzheimers_inference(
    *,
    model_inference: Dict[str, Any],
    bn_inference: Dict[str, Any],
) -> Dict[str, Any]:
    target_slugs = {CSV1_SLUG, CSV2_SLUG}

    tabular_votes: List[Dict[str, Any]] = []
    for row in model_inference.get("rows", []):
        if not isinstance(row, dict):
            continue
        slug = str(row.get("model_slug", ""))
        if slug not in target_slugs:
            continue

        pred_raw = row.get("pred_label")
        pred_bin = _to_binary_label(pred_raw)
        tabular_votes.append(
            {
                "model_slug": slug,
                "model_prefix": row.get("model_prefix"),
                "model_name": row.get("model_name"),
                "pred_label_raw": pred_raw,
                "pred_label_binary": pred_bin,
                "alzheimers_yes_no": _yes_no_from_binary(pred_bin),
                "confidence": row.get("confidence"),
            }
        )

    yes_votes = int(sum(1 for x in tabular_votes if x.get("pred_label_binary") == 1))
    no_votes = int(sum(1 for x in tabular_votes if x.get("pred_label_binary") == 0))
    tab_majority: Optional[int] = None
    if yes_votes > no_votes:
        tab_majority = 1
    elif no_votes > yes_votes:
        tab_majority = 0

    bn_vote_raw: Any = None
    bn_vote_bin: Optional[int] = None
    bn_vote_prob: Any = None
    bn_rows = bn_inference.get("rows", []) if isinstance(bn_inference, dict) else []
    if bn_rows and isinstance(bn_rows[0], dict):
        first_bn = bn_rows[0]
        bn_vote_raw = first_bn.get("pred_state")
        bn_vote_bin = _to_binary_label(bn_vote_raw)
        bn_vote_prob = first_bn.get("pred_prob")

    tab_binary_votes = [x.get("pred_label_binary") for x in tabular_votes if x.get("pred_label_binary") in {0, 1}]

    final_bin: Optional[int]
    final_source: str
    if tab_majority is not None:
        final_bin = tab_majority
        final_source = "tabular_model_majority"
    elif len(tab_binary_votes) == 1:
        final_bin = int(tab_binary_votes[0])
        final_source = "single_tabular_vote"
    elif tabular_votes:
        fallback_bin = _to_binary_label(tabular_votes[0].get("pred_label_raw"))
        final_bin = fallback_bin
        final_source = "first_tabular_model"
    elif bn_vote_bin is not None:
        final_bin = bn_vote_bin
        final_source = "bn_inference.pred_state"
    else:
        final_bin = None
        final_source = "unavailable"

    return {
        "available": bool(tabular_votes) or bn_vote_bin is not None,
        "label_mapping": {"1": "yes", "0": "no"},
        "validation_rules": {
            "accepted_positive_tokens": sorted(_YES_LABEL_TOKENS),
            "accepted_negative_tokens": sorted(_NO_LABEL_TOKENS),
            "non_binary_values": "excluded from voting",
        },
        "source_priority": [
            "tabular_model_majority",
            "single_tabular_vote",
            "first_tabular_model",
            "bn_inference.pred_state",
        ],
        "bn_vote": {
            "pred_state_raw": bn_vote_raw,
            "pred_state_binary": bn_vote_bin,
            "alzheimers_yes_no": _yes_no_from_binary(bn_vote_bin),
            "pred_prob": bn_vote_prob,
        },
        "tabular_model_votes": tabular_votes,
        "tabular_vote_counts": {"yes": yes_votes, "no": no_votes},
        "final_binary": final_bin,
        "final_yes_no": _yes_no_from_binary(final_bin),
        "final_source": final_source,
    }


def _build_user_model_predictions(model_inference: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = model_inference.get("rows", []) if isinstance(model_inference, dict) else []
    out: List[Dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue

        pred_raw = row.get("pred_label")
        pred_bin = _to_binary_label(pred_raw)
        item: Dict[str, Any] = {
            "model_slug": row.get("model_slug"),
            "model_name": row.get("model_name"),
            "model_type": row.get("model_type"),
            "pred_label": pred_raw,
            "confidence": row.get("confidence"),
        }
        input_path = row.get("input_path")
        if input_path is not None:
            item["input_path"] = input_path
        yes_no = _yes_no_from_binary(pred_bin)
        if yes_no is not None:
            item["alzheimers_yes_no"] = yes_no
        out.append(item)
    return out


def _build_user_image_model_trace(model_inference: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = model_inference.get("rows", []) if isinstance(model_inference, dict) else []

    by_image: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        if str(row.get("model_type", "")).strip().lower() != "image":
            continue

        image_path = row.get("input_path")
        if not isinstance(image_path, str) or not image_path.strip():
            continue

        pred_raw = row.get("pred_label")
        pred_bin = _to_binary_label(pred_raw)
        by_image.setdefault(image_path, []).append(
            {
                "model_slug": row.get("model_slug"),
                "model_name": row.get("model_name"),
                "pred_label": pred_raw,
                "pred_class": row.get("pred_class"),
                "confidence": row.get("confidence"),
                "alzheimers_yes_no": _yes_no_from_binary(pred_bin),
            }
        )

    out: List[Dict[str, Any]] = []
    for image_path in sorted(by_image.keys()):
        out.append(
            {
                "input_image": image_path,
                "predictions": by_image[image_path],
            }
        )
    return out


def _build_user_csv_model_trace(model_inference: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = model_inference.get("rows", []) if isinstance(model_inference, dict) else []

    by_csv: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        if str(row.get("model_type", "")).strip().lower() != "tabular":
            continue

        csv_path = row.get("input_path")
        if not isinstance(csv_path, str) or not csv_path.strip():
            continue

        pred_raw = row.get("pred_label")
        pred_bin = _to_binary_label(pred_raw)
        by_csv.setdefault(csv_path, []).append(
            {
                "model_slug": row.get("model_slug"),
                "model_name": row.get("model_name"),
                "pred_label": pred_raw,
                "pred_class": row.get("pred_class"),
                "true_label": row.get("true_label"),
                "confidence": row.get("confidence"),
                "correct": row.get("correct"),
                "alzheimers_yes_no": _yes_no_from_binary(pred_bin),
            }
        )

    out: List[Dict[str, Any]] = []
    for csv_path in sorted(by_csv.keys()):
        out.append(
            {
                "input_csv": csv_path,
                "predictions": by_csv[csv_path],
            }
        )
    return out


def _build_user_explanatory_images(artifacts: Dict[str, str]) -> Dict[str, str]:
    keys = [
        "bn_overlay_png",
        "bn_structure_png",
        "association_heatmap_png",
        "cvar_distribution_png",
        "cvar_by_model_png",
    ]
    out: Dict[str, str] = {}
    for k in keys:
        v = artifacts.get(k)
        if v:
            out[k] = v
    return out


def run_upload_inference(
    *,
    csv_uploads: Optional[Sequence[NamedUpload]] = None,
    image_uploads: Optional[Sequence[NamedUpload]] = None,
    csv1_filename: Optional[str] = None,
    csv1_bytes: Optional[bytes] = None,
    csv2_filename: Optional[str] = None,
    csv2_bytes: Optional[bytes] = None,
    img1_filename: Optional[str] = None,
    img1_bytes: Optional[bytes] = None,
    img2_filename: Optional[str] = None,
    img2_bytes: Optional[bytes] = None,
    config: Optional[WebInferenceConfig] = None,
    person_id: Optional[str] = None,
) -> Dict[str, Any]:
    cfg = config or WebInferenceConfig()

    csv_uploads_list = list(csv_uploads or [])
    image_uploads_list = list(image_uploads or [])

    # Backward compatibility for legacy fixed-4 arguments.
    if not csv_uploads_list and csv1_filename is not None and csv1_bytes is not None:
        csv_uploads_list.append(NamedUpload(field_name="csv1", filename=csv1_filename, payload=csv1_bytes))
    if not csv_uploads_list and csv2_filename is not None and csv2_bytes is not None:
        csv_uploads_list.append(NamedUpload(field_name="csv2", filename=csv2_filename, payload=csv2_bytes))
    elif csv2_filename is not None and csv2_bytes is not None and len(csv_uploads_list) == 1:
        csv_uploads_list.append(NamedUpload(field_name="csv2", filename=csv2_filename, payload=csv2_bytes))

    if not image_uploads_list and img1_filename is not None and img1_bytes is not None:
        image_uploads_list.append(NamedUpload(field_name="img1", filename=img1_filename, payload=img1_bytes))
    if not image_uploads_list and img2_filename is not None and img2_bytes is not None:
        image_uploads_list.append(NamedUpload(field_name="img2", filename=img2_filename, payload=img2_bytes))
    elif img2_filename is not None and img2_bytes is not None and len(image_uploads_list) == 1:
        image_uploads_list.append(NamedUpload(field_name="img2", filename=img2_filename, payload=img2_bytes))

    if not csv_uploads_list:
        csv_uploads_list = []
    if not image_uploads_list:
        image_uploads_list = []
    if not csv_uploads_list and not image_uploads_list:
        raise ValueError("At least one CSV or image upload is required.")

    request_id = _new_request_id()
    created_utc = _now_utc_iso()

    requests_root = resolve_output_dir(cfg.requests_root, default_rel=DEFAULT_REQUESTS_ROOT)
    request_dir = requests_root / request_id
    inputs_dir = request_dir / "inputs"
    artifacts_root = request_dir / "artifacts"
    csv_out_dir = artifacts_root / "csv"
    cvar_out_dir = artifacts_root / "cvar" / "confidence"
    corr_out_dir = artifacts_root / "corr_matrix"
    bn_out_dir = artifacts_root / "bn_inference"
    logs_dir = request_dir / "logs"

    for d in [inputs_dir, csv_out_dir, cvar_out_dir, corr_out_dir, bn_out_dir, logs_dir]:
        d.mkdir(parents=True, exist_ok=True)

    model_catalog = _discover_model_catalog(cfg.models_dir)
    tabular_slugs = list(model_catalog.get("tabular", {}).keys())
    image_slugs = list(model_catalog.get("image", {}).keys())

    staged_csvs: List[Path] = []
    csv_dfs: List[pd.DataFrame] = []
    for i, up in enumerate(csv_uploads_list, 1):
        p = _stage_csv_input(
            field_name=up.field_name or f"csv{i}",
            filename=up.filename,
            payload=up.payload,
            inputs_dir=inputs_dir,
        )
        staged_csvs.append(p)
        csv_dfs.append(_read_single_row_csv(p, label=up.field_name or f"csv{i}"))

    person_id_value = _resolve_person_id_many(csv_dfs, explicit_person_id=person_id)

    normalized_csvs: List[Path] = []
    for i, df in enumerate(csv_dfs, 1):
        df_norm, _, _ = _normalize_key(df, person_id=person_id_value)
        p_norm = inputs_dir / f"csv{i}_normalized.csv"
        df_norm.to_csv(p_norm, index=False)
        normalized_csvs.append(p_norm)

    staged_images: List[Path] = []
    for i, up in enumerate(image_uploads_list, 1):
        p = _stage_image_input(
            field_name=up.field_name or f"img{i}",
            filename=up.filename,
            payload=up.payload,
            inputs_dir=inputs_dir,
        )
        staged_images.append(p)

    expected_cols_by_slug = _load_tabular_expected_by_slug(model_catalog.get("tabular", {}))
    tab_assign = _assign_csv_uploads_to_slugs(
        csv_upload_paths=normalized_csvs,
        tabular_slugs=tabular_slugs,
        expected_cols_by_slug=expected_cols_by_slug,
        person_id=person_id_value,
    )
    img_assign = _assign_image_uploads_to_slugs(
        image_upload_paths=staged_images,
        image_slugs=image_slugs,
    )

    manifest_path = csv_out_dir / PERSON_MANIFEST_CSV
    _build_manifest_for_assignments(
        manifest_path=manifest_path,
        person_id=person_id_value,
        tabular_assignments=tab_assign,
        image_assignments=img_assign,
    )

    _run_pipeline_step(
        step_name="01_make_person_csv",
        python_exe=cfg.python_exe,
        script_path="scripts/make_person_csv.py",
        script_args=[
            "--person_manifest",
            str(manifest_path),
            "--person_id",
            person_id_value,
            "--models_dir",
            cfg.models_dir,
            "--out_dir",
            str(csv_out_dir),
            "--allow_missing_target",
        ],
        logs_dir=logs_dir,
    )

    scored_csv = csv_out_dir / PERSON_MODELS_WIDE_CSV
    if not scored_csv.exists():
        raise RuntimeError(
            f"Expected scoring output was not produced: {_portable_rel(scored_csv)}"
        )

    _run_pipeline_step(
        step_name="02_cvar_confidence",
        python_exe=cfg.python_exe,
        script_path="scripts/cvar.py",
        script_args=[
            "--csv",
            str(scored_csv),
            "--out_dir",
            str(cvar_out_dir),
            "--metric_suffix",
            "confidence",
        ],
        logs_dir=logs_dir,
    )

    _run_pipeline_step(
        step_name="03_corr_matrix",
        python_exe=cfg.python_exe,
        script_path="scripts/make_corr_matrix.py",
        script_args=[
            "--csv",
            str(scored_csv),
            "--out_dir",
            str(corr_out_dir),
        ],
        logs_dir=logs_dir,
    )

    _run_pipeline_step(
        step_name="04_bn_inference",
        python_exe=cfg.python_exe,
        script_path="scripts/infer_bn_from_outputs.py",
        script_args=[
            "--csv",
            str(scored_csv),
            "--bn_model",
            cfg.bn_model,
            "--reference_csv",
            cfg.bn_reference_csv,
            "--out_dir",
            str(bn_out_dir),
            "--evidence_suffix",
            "confidence",
        ],
        logs_dir=logs_dir,
    )

    bundle_path = request_dir / "artifacts_bundle.zip"
    _bundle_artifacts_dir(artifacts_root, bundle_path)

    model_inference_payload = _collect_model_inference_payload(
        csv_out_dir,
        person_id=person_id_value,
        max_rows=200,
    )
    bn_inference_payload = _collect_bn_inference_payload(bn_out_dir, max_rows=50)
    alzheimers_inference_payload = _derive_alzheimers_inference(
        model_inference=model_inference_payload,
        bn_inference=bn_inference_payload,
    )

    artifacts_payload = _collect_artifacts(artifacts_root, person_id=person_id_value)
    result = {
        "person_id": person_id_value,
        "diagnosis": {
            "alzheimers_yes_no": alzheimers_inference_payload.get("final_yes_no"),
            "alzheimers_binary": alzheimers_inference_payload.get("final_binary"),
            "source": alzheimers_inference_payload.get("final_source"),
        },
        "model_predictions": _build_user_model_predictions(model_inference_payload),
        "csv_model_trace": _build_user_csv_model_trace(model_inference_payload),
        "image_model_trace": _build_user_image_model_trace(model_inference_payload),
        "explanatory_images": _build_user_explanatory_images(artifacts_payload),
    }

    summary_json = request_dir / "result_summary.json"
    summary_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def run_upload_inference_from_paths(
    *,
    csv_paths: Optional[Sequence[str]] = None,
    image_paths: Optional[Sequence[str]] = None,
    csv1_path: Optional[str] = None,
    csv2_path: Optional[str] = None,
    img1_path: Optional[str] = None,
    img2_path: Optional[str] = None,
    config: Optional[WebInferenceConfig] = None,
    person_id: Optional[str] = None,
) -> Dict[str, Any]:
    csv_paths_list = list(csv_paths or [])
    image_paths_list = list(image_paths or [])

    if not csv_paths_list:
        if csv1_path:
            csv_paths_list.append(csv1_path)
        if csv2_path:
            csv_paths_list.append(csv2_path)
    if not image_paths_list:
        if img1_path:
            image_paths_list.append(img1_path)
        if img2_path:
            image_paths_list.append(img2_path)

    if not csv_paths_list and not image_paths_list:
        raise ValueError("At least one CSV or image path must be provided.")

    csv_uploads: List[NamedUpload] = []
    for i, raw in enumerate(csv_paths_list, 1):
        p = resolve_existing_path(raw, must_exist=True)
        csv_uploads.append(
            NamedUpload(field_name=f"csv{i}", filename=p.name, payload=p.read_bytes())
        )

    image_uploads: List[NamedUpload] = []
    for i, raw in enumerate(image_paths_list, 1):
        p = resolve_existing_path(raw, must_exist=True)
        image_uploads.append(
            NamedUpload(field_name=f"img{i}", filename=p.name, payload=p.read_bytes())
        )

    return run_upload_inference(
        csv_uploads=csv_uploads,
        image_uploads=image_uploads,
        config=config,
        person_id=person_id,
    )

