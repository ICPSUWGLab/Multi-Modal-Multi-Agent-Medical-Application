#!/usr/bin/env python3

from __future__ import annotations

import json, re, traceback
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Set

import numpy as np
import pandas as pd

import joblib

TORCH_AVAILABLE = True
TORCH_IMPORT_ERROR: Optional[Exception] = None
try:
    import torch
    from torch import nn
    from PIL import Image
    import torchvision.transforms as T
    from torchvision.models import resnet18, resnet34, resnet50
except Exception as _torch_import_err:
    TORCH_AVAILABLE = False
    TORCH_IMPORT_ERROR = _torch_import_err
    torch = None
    nn = Any
    Image = None
    T = Any
    resnet18 = resnet34 = resnet50 = None

warnings.filterwarnings(
    "ignore",
    message=r"X has feature names, but .* was fitted without feature names",
    category=UserWarning,
)
try:
    from sklearn.exceptions import InconsistentVersionWarning
except Exception:
    InconsistentVersionWarning = None

if InconsistentVersionWarning is not None:
    warnings.filterwarnings(
        "ignore",
        category=InconsistentVersionWarning,
    )

from shared.artifact_contracts import (
    PERSON_MANIFEST_CSV,
    PERSON_MODEL_INFERENCE_JSON,
    PERSON_MODELS_WIDE_CSV,
    PERSON_PREFIX_MAP_JSON,
    require_columns,
)
from shared.path_policy import candidate_roots, resolve_existing_path, resolve_output_dir, to_portable
from shared.sklearn_compat import ensure_sklearn_pickle_compat


ensure_sklearn_pickle_compat()

MODELS_DIR = "models"
ARTIFACTS_DIR_CANDIDATES = [root / "artifacts" for root in candidate_roots()]

OUTPUT_DIR = Path("artifacts/csv")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
LOG_VERBOSE = False
_LOGGED_ONCE: Set[str] = set()

_LEVELS = ("DEBUG", "INFO", "WARN", "ERROR", "FATAL", "SUMMARY")


def _emit(msg: str, *, default_level: str = "INFO") -> None:
    """Print a formatted log line with timestamp and level."""
    from time import strftime

    text = str(msg).strip()
    level = default_level.upper()
    body = text
    for candidate in _LEVELS:
        token = f"[{candidate}]"
        if text.startswith(token):
            level = candidate
            body = text[len(token):].lstrip()
            break
    print(f"[{strftime('%H:%M:%S')}] [{level}] {body}")


def log(msg: str) -> None:
    """Log an info-level message."""
    _emit(msg, default_level="INFO")


def log_debug(msg: str) -> None:
    """Log a debug-level message when verbose mode is enabled."""
    if LOG_VERBOSE:
        _emit(msg, default_level="DEBUG")


def log_warn(msg: str) -> None:
    """Log a warning-level message."""
    _emit(msg, default_level="WARN")


def log_error(msg: str) -> None:
    """Log an error-level message."""
    _emit(msg, default_level="ERROR")


def log_once(key: str, msg: str) -> None:
    """Log a message once per unique key."""
    if key in _LOGGED_ONCE:
        return
    _LOGGED_ONCE.add(key)
    log(msg)


def image_runtime_available() -> bool:
    """Return whether torch image runtime dependencies are available."""
    return TORCH_AVAILABLE

def slugify(name: str) -> str:
    """Convert a name to a filesystem safe slug."""
    s = "".join(ch.lower() if ch.isalnum() else "_" for ch in str(name)).strip("_")
    return "_".join([p for p in s.split("_") if p])

def guess_slug_from_model_path(p: Path) -> str:
    """Infer a dataset slug from a model filename."""
    return slugify(p.stem.replace("_full", ""))

def is_tabular_model(path: Path) -> bool:
    """Return whether a path looks like a tabular model artifact."""
    return path.suffix.lower() in {".pkl", ".joblib"}

def is_image_model(path: Path) -> bool:
    """Return whether a path looks like an image model artifact."""
    if not image_runtime_available():
        return False
    return path.suffix.lower() in {".pt", ".pth"}


def _is_state_dict_like(obj: Any) -> bool:
    """Return whether an object resembles a torch state dict."""
    if not image_runtime_available():
        return False
    if not isinstance(obj, dict) or not obj:
        return False
    tensor_like = sum(1 for v in obj.values() if torch.is_tensor(v))
    return tensor_like >= max(1, len(obj) // 2)


def _strip_module_prefix(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Strip DataParallel 'module.' prefixes from state dict keys."""
    keys = [str(k) for k in state_dict.keys()]
    if keys and all(k.startswith("module.") for k in keys):
        return {str(k)[7:]: v for k, v in state_dict.items()}
    return {str(k): v for k, v in state_dict.items()}


def _infer_resnet_depth_from_state_dict(state_dict: Dict[str, Any], default: int = 18) -> int:
    """Infer a ResNet depth from checkpoint key patterns."""
    keys = [str(k) for k in state_dict.keys()]

    if any(".conv3." in k for k in keys):
        return 50

    layer1_blocks = {
        int(m.group(1))
        for k in keys
        for m in [re.search(r"layer1\.(\d+)\.", k)]
        if m is not None
    }
    if layer1_blocks and max(layer1_blocks) >= 2:
        return 34

    return default


def _build_resnet_for_state(depth: int, in_channels: int, n_classes: int):
    """Build a ResNet compatible with checkpoint metadata."""
    if not image_runtime_available():
        raise RuntimeError(
            "Image model support is unavailable because torch/torchvision could not be imported."
        )
    if depth == 18:
        backbone = resnet18(weights=None)
    elif depth == 34:
        backbone = resnet34(weights=None)
    elif depth == 50:
        backbone = resnet50(weights=None)
    else:
        raise RuntimeError(f"Unsupported ResNet depth={depth}")

    if backbone.conv1.in_channels != in_channels:
        old_conv = backbone.conv1
        backbone.conv1 = nn.Conv2d(
            in_channels=in_channels,
            out_channels=old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=(old_conv.bias is not None),
        )

    in_features = backbone.fc.in_features
    backbone.fc = nn.Linear(in_features, n_classes)
    return backbone

def load_json_if_exists(p: Path) -> Optional[Dict[str, Any]]:
    """Load and return JSON content if a file exists."""
    try:
        if p.exists():
            log_debug(f"[ARTIFACTS] reading {p}")
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        else:
            log_debug(f"[ARTIFACTS] missing {p}")
    except Exception as e:
        log_warn(f"[ARTIFACTS] failed to read {p}: {e}")
    return None

def find_artifact_jsons(slug: str) -> Tuple[Optional[Dict], Optional[Dict]]:
    """Find metrics and metadata JSON artifacts for a model slug."""
    tried: List[Path] = []
    for root in ARTIFACTS_DIR_CANDIDATES:
        flat_metrics_path = root / "csv" / f"metrics_{slug}.json"
        mdir = root / slug
        metrics_path = mdir / "metrics.json"
        meta_paths = [mdir / f"{slug}_meta.json", mdir / "meta.json"]

        tried += [flat_metrics_path, metrics_path] + meta_paths
        metrics = load_json_if_exists(flat_metrics_path)
        if metrics is None:
            metrics = load_json_if_exists(metrics_path)
        meta = None
        for mp in meta_paths:
            meta = load_json_if_exists(mp)
            if meta is not None:
                break

        if metrics is not None or meta is not None:
            log_debug(f"[ARTIFACTS] FOUND for '{slug}' under {mdir}")
            return metrics, meta

    preview = "; ".join(str(p) for p in tried[:4])
    more = f" (+{len(tried)-4} more)" if len(tried) > 4 else ""
    log_debug(f"[ARTIFACTS] NOT FOUND for '{slug}'. Tried: {preview}{more}")
    return None, None


def resolve_manifest_cell_path(raw: Any) -> Optional[Path]:
    """Resolve a manifest cell value into an existing filesystem path."""
    if raw is None or pd.isna(raw):
        return None
    text = str(raw).strip()
    if not text:
        return None
    return resolve_existing_path(text, must_exist=True)

def print_cols_from_csv(csv_path: Path, label: str, limit: int = 50) -> List[str]:
    """Read and log CSV column names for diagnostics."""
    try:
        cols = pd.read_csv(csv_path, nrows=0).columns.astype(str).tolist()
        sample = ", ".join(cols[:limit])
        suffix = "" if len(cols) <= limit else f", ... (+{len(cols)-limit} more)"
        log_debug(f"[{label}] columns({len(cols)}): {sample}{suffix}")
        return cols
    except Exception as e:
        log_warn(f"[{label}] failed to read columns: {e}")
        return []

def expected_input_cols(pipe) -> Optional[set]:
    """Extract expected input column names from a pipeline."""
    try:
        if hasattr(pipe, "feature_names_in_"):
            return set(map(str, pipe.feature_names_in_))
        if hasattr(pipe, "named_steps"):
            for step in getattr(pipe, "named_steps").values():
                if hasattr(step, "feature_names_in_"):
                    return set(map(str, step.feature_names_in_))
    except Exception:
        pass
    return None

def summarize_nonnull(df: pd.DataFrame, prefixes: List[str]) -> None:
    """Log non null coverage summary for metric column groups."""
    if df.empty:
        log("[SUMMARY] DataFrame is empty; no non-null to summarize.")
        return
    sums = {}
    for pref in prefixes:
        cols = [c for c in df.columns if c.startswith(pref)]
        if cols:
            sums[pref] = int(df[cols].notna().any(axis=1).sum())
    total = len(df)
    if sums:
        s = " | ".join(f"{k}:{v}/{total}" for k,v in sums.items())
        log(f"[SUMMARY] Rows with any non-null metrics per prefix -> {s}")

_TABULAR_CACHE: Dict[str, Any] = {}
_TABULAR_EXPECTED: Dict[str, set] = {}
_IMAGE_CACHE: Dict[str, Tuple[nn.Module, Dict]] = {}

def get_tabular_pipe(model_path: Path):
    """Load and cache a tabular model pipeline and expected schema."""
    key = str(model_path.resolve())
    if key not in _TABULAR_CACHE:
        log_debug(f"[LOAD] joblib.load: {model_path.name}")
        pipe = joblib.load(model_path)
        _TABULAR_CACHE[key] = pipe
        _TABULAR_EXPECTED[key] = expected_input_cols(pipe) or set()
        log_debug(
            f"[LOAD] tabular model ready: file={model_path.name} "
            f"expected_features={len(_TABULAR_EXPECTED[key])}"
        )
    return _TABULAR_CACHE[key], _TABULAR_EXPECTED[key]

def get_image_model(model_path: Path, meta: Optional[Dict]):
    """Load and cache an image model and metadata."""
    if not image_runtime_available():
        raise RuntimeError(
            "Cannot load image model because torch/torchvision is unavailable: "
            f"{TORCH_IMPORT_ERROR}"
        )
    key = str(model_path.resolve())
    if key not in _IMAGE_CACHE:
        log_debug(f"[LOAD] torch.load: {model_path.name}")
        model, info2 = load_image_model_from_pt(model_path, meta)
        _IMAGE_CACHE[key] = (model, info2)
        log_debug(f"[LOAD] image model ready: classes={len(info2.get('classes', [])) if info2 else 'NA'}")
    return _IMAGE_CACHE[key]

YESNO_MAP = {"yes":1,"y":1,"true":1,"1":1,"no":0,"n":0,"false":0,"0":0}

def coerce_target_series(s: pd.Series) -> pd.Series:
    """Coerce heterogeneous target labels into integer classes."""
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(int)
    low = s.astype(str).str.lower().map(YESNO_MAP)
    if low.isna().mean() < 0.2 and set(low.dropna().unique()) <= {0,1}:
        return low.fillna(0).astype(int)
    vals, _ = pd.factorize(s, sort=True)
    return pd.Series(vals, index=s.index)

def run_tabular_single(
    model_path: Path,
    metrics: Optional[Dict],
    csv_path: Path,
    key_col: str,
    key_val: Any,
    target_col: str = "Target",
    row_index: Optional[int] = None,
    allow_missing_target: bool = False,
) -> Optional[Dict]:
    """Run one tabular model prediction for a single manifest record."""
    slug = guess_slug_from_model_path(model_path)
    pipe, exp = get_tabular_pipe(model_path)

    class_names: Optional[List[str]] = None
    classes_attr = getattr(pipe, "classes_", None)
    if classes_attr is not None:
        try:
            class_names = [str(x) for x in list(classes_attr)]
        except Exception:
            class_names = None

    df = pd.read_csv(csv_path)
    log_debug(
        f"[{slug}] using CSV={csv_path.name} | shape={df.shape} | "
        f"key_col={key_col} key_val={key_val} row_index={row_index}"
    )

    idx = None

    if key_col in df.columns:
        loc = df.index[df[key_col].astype(str) == str(key_val)]
        if len(loc) > 0:
            idx = int(loc[0])
        else:
            log_debug(
                f"[{slug}] key_col '{key_col}' exists but key_val '{key_val}' "
                f"not found in CSV"
            )

    if idx is None and row_index is not None and 0 <= int(row_index) < len(df):
        idx = int(row_index)
        log_debug(f"[{slug}] falling back to manifest row_index={idx}")

    if idx is None:
        for c in df.columns:
            loc = df.index[df[c].astype(str) == str(key_val)]
            if len(loc) == 1:
                idx = int(loc[0])
                key_col = str(c)
                log_debug(f"[{slug}] auto-detected key_col='{key_col}' for key_val={key_val}")
                break

    if idx is None:
        sample_cols = ", ".join(map(str, df.columns[:40])) + (
            "..." if len(df.columns) > 40 else ""
        )
        log_once(
            f"row_not_found::{slug}::{csv_path.name}",
            f"[{slug}] could not locate row for key_val '{key_val}' in "
            f"{csv_path.name}; available columns: {sample_cols}. "
            "Further row-not-found logs for this model/CSV are suppressed."
        )
        return None

    def _infer_target(df_: pd.DataFrame, slug_: str) -> Optional[str]:
        """Infer a likely target column from dataset and model context."""
        t_guess = (metrics or {}).get("target")
        if t_guess and t_guess in df_.columns:
            log_debug(f"[{slug_}] using target_col from metrics.json: '{t_guess}'")
            return t_guess

        candidates: List[str] = []

        if "alzheimer_s_disease_dataset" in slug_:
            candidates.append("Diagnosis")

        if "alzheimers_prediction_dataset_global" in slug_:
            candidates.extend(
                [
                    "Alzheimerâ€™s Diagnosis",
                    "Alzheimer's Diagnosis",
                ]
            )

        for c in df_.columns:
            if "diagnos" in str(c).lower():
                candidates.append(str(c))

        if df_.shape[0] > 0:
            for c in df_.columns[::-1]:
                nunq = df_[c].nunique(dropna=False)
                if 2 <= nunq <= min(10, max(2, df_.shape[0] // 5)):
                    candidates.append(str(c))

        for cand in candidates:
            if cand in df_.columns:
                log_debug(f"[{slug_}] inferred target_col='{cand}' via heuristics")
                return cand

        return None

    target_available = True
    if target_col not in df.columns:
        inferred = _infer_target(df, slug)
        if inferred is None:
            sample_cols = ", ".join(map(str, df.columns[:40])) + (
                "..." if len(df.columns) > 40 else ""
            )
            if not allow_missing_target:
                log_once(
                    f"target_missing::{slug}::{csv_path.name}",
                    f"[{slug}] target column '{target_col}' missing in "
                    f"{csv_path.name}; available: {sample_cols}. "
                    "Further target-missing logs for this model/CSV are suppressed."
                )
                return None
            target_available = False
            log_once(
                f"target_missing_allowed::{slug}::{csv_path.name}",
                f"[{slug}] target column '{target_col}' missing in {csv_path.name}; "
                "running in targetless inference mode (prediction/confidence only).",
            )
        else:
            target_col = inferred

    if target_available:
        y_true_full = coerce_target_series(df[target_col])
        X = df.drop(columns=[target_col])
    else:
        y_true_full = None
        X = df.copy()

    if exp:
        df_cols = set(map(str, X.columns))
        missing = sorted(list(exp - df_cols))
        extra = sorted(list(df_cols - exp))
        if missing:
            log_once(
                f"schema_missing::{slug}",
                f"[{slug}] SCHEMA CHECK: expected={len(exp)} present={len(df_cols)} "
                f"| missing({len(missing)}): {', '.join(missing[:25])}"
                f"{' ...' if len(missing) > 25 else ''}. "
                "Further schema-missing logs for this model are suppressed."
            )
            return None
        if extra:
            log_once(
                f"schema_extra::{slug}",
                f"[{slug}] SCHEMA CHECK: extra (ignored) columns: "
                f"{', '.join(extra[:25])}{' ...' if len(extra) > 25 else ''}. "
                "Further schema-extra logs for this model are suppressed."
            )

        X = X.loc[:, sorted(exp, key=lambda k: k)]

    rowX = X.loc[idx:idx]
    y_true = int(y_true_full.loc[idx]) if (target_available and y_true_full is not None) else None

    try:
        y_pred = pipe.predict(rowX)[0]
    except Exception as e:
        log_once(
            f"predict_failed::{slug}",
            f"[{slug}] predict() failed: {e}. "
            "Further predict-failed logs for this model are suppressed."
        )
        log_debug(traceback.format_exc())
        return None

    proba = None
    try:
        proba = pipe.predict_proba(rowX)[0]
    except Exception as e:
        log_debug(f"[{slug}] predict_proba() not available: {e}")

    if proba is not None and len(proba) > 0:
        conf = float(np.max(proba))
        if y_true is not None and y_true < len(proba):
            p_true = float(proba[y_true])
            max_other = (
                float(np.max(np.delete(proba, y_true)))
                if len(proba) > 1
                else float("nan")
            )
            margin = (
                p_true - max_other
                if np.isfinite(p_true) and np.isfinite(max_other)
                else float("nan")
            )
        else:
            p_true = float("nan")
            margin = float("nan")
    else:
        conf = float("nan")
        p_true = float("nan")
        margin = float("nan")

    pred = int(y_pred)
    pred_class = None
    if class_names is not None and 0 <= pred < len(class_names):
        pred_class = class_names[pred]

    if y_true is None:
        correct = float("nan")
        sc = float("nan")
    else:
        correct = int(pred == y_true)
        sc = (2 * correct - 1) * conf if np.isfinite(conf) else float("nan")

    margin_str = f"{margin:.4f}" if np.isfinite(margin) else "nan"
    log_debug(f"[{slug}] pred={pred} true={y_true} correct={correct} conf={conf:.4f} margin={margin_str}")

    return {
        "model_name": model_path.name,
        "model_type": "tabular",
        "slug": slug,
        "record_id": f"{slug}::row_{idx}",
        "true_label": y_true,
        "pred_label": pred,
        "pred_class": pred_class,
        "confidence": conf,
        "p_true": p_true,
        "margin": margin,
        "sc": sc,
        "correct": correct,
        "input_path": to_portable(csv_path),
    }


def load_image_model_from_pt(model_path: Path, meta: Optional[Dict]) -> Tuple[nn.Module, Dict]:
    """Load a torch image model checkpoint with flexible formats."""
    if not image_runtime_available():
        raise RuntimeError(
            "Cannot load image model because torch/torchvision is unavailable: "
            f"{TORCH_IMPORT_ERROR}"
        )
    obj = torch.load(model_path, map_location="cpu")
    info: Dict[str, Any] = dict(meta or {})

    if isinstance(obj, nn.Module):
        model = obj
        model.eval()
        return model, info

    if isinstance(obj, dict):
        payload: Dict[str, Any] = obj
        state_dict: Optional[Dict[str, Any]] = None

        if "model_state" in obj and isinstance(obj["model_state"], dict):
            state_dict = obj["model_state"]
        elif "state_dict" in obj and isinstance(obj["state_dict"], dict):
            state_dict = obj["state_dict"]
        elif _is_state_dict_like(obj):
            state_dict = obj
            payload = {}

        if state_dict is None:
            raise RuntimeError(
                f"Checkpoint at {model_path} is a dict but has no usable state_dict payload. "
                f"Available keys: {list(obj.keys())[:20]}"
            )

        state_dict = _strip_module_prefix(state_dict)

        classes = payload.get("classes") or info.get("classes")
        if classes is not None:
            classes = list(classes)
            n_classes = len(classes)
        else:
            fc_w = state_dict.get("fc.weight")
            if torch.is_tensor(fc_w) and fc_w.ndim >= 2:
                n_classes = int(fc_w.shape[0])
            else:
                n_classes = int(payload.get("n_classes", info.get("n_classes", 2)))

        conv1_w = state_dict.get("conv1.weight")
        inferred_in_channels = (
            int(conv1_w.shape[1])
            if torch.is_tensor(conv1_w) and conv1_w.ndim >= 2
            else None
        )
        in_channels = int(
            payload.get(
                "in_channels",
                info.get("in_channels", inferred_in_channels if inferred_in_channels is not None else 3),
            )
        )

        inferred_depth = _infer_resnet_depth_from_state_dict(state_dict, default=18)
        requested_depth = int(payload.get("depth", info.get("depth", inferred_depth)))
        depth_candidates: List[int] = []
        for cand in [requested_depth, inferred_depth, 18, 34, 50]:
            if cand in {18, 34, 50} and cand not in depth_candidates:
                depth_candidates.append(cand)

        backbone: Optional[nn.Module] = None
        last_err: Optional[Exception] = None
        loaded_depth: Optional[int] = None
        for depth in depth_candidates:
            trial_model = _build_resnet_for_state(depth, in_channels, n_classes)
            try:
                trial_model.load_state_dict(state_dict, strict=True)
                backbone = trial_model
                loaded_depth = depth
                break
            except Exception as e:
                last_err = e

        if backbone is None:
            raise RuntimeError(
                f"Unable to load checkpoint {model_path} as ResNet18/34/50. Last error: {last_err}"
            )

        for k, v in payload.items():
            if k in {"model_state", "state_dict"}:
                continue
            if k not in info:
                info[k] = v

        if classes is not None:
            info["classes"] = classes
        info["n_classes"] = int(n_classes)
        info["in_channels"] = int(in_channels)
        if loaded_depth is not None:
            info["depth"] = int(loaded_depth)

        model = backbone
        model.eval()
        return model, info

    raise RuntimeError(
        f"Unknown image checkpoint format at {model_path}; got object of type {type(obj)}"
    )

def img_transform_from_info(info: Dict) -> T.Compose:
    """Build an image transform pipeline from model metadata."""
    if not image_runtime_available():
        raise RuntimeError(
            "Cannot build image transforms because torch/torchvision is unavailable: "
            f"{TORCH_IMPORT_ERROR}"
        )
    img_size = int(info.get("img_size", 224))
    in_channels = int(info.get("in_channels", 3))

    norm = info.get("normalization") or {}
    mean = norm.get("mean")
    std  = norm.get("std")

    if mean is None or std is None or len(mean) != in_channels or len(std) != in_channels:
        if in_channels == 1:
            mean = [0.5]
            std  = [0.5]
        else:
            mean = [0.485, 0.456, 0.406]
            std  = [0.229, 0.224, 0.225]

    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])

def run_image_single(
    model_path: Path,
    metrics: Optional[Dict],
    meta: Optional[Dict],
    img_path: Path,
    true_label_from_meta: Optional[int] = None,
) -> Optional[Dict]:
    """Run one image model prediction for a single image path."""
    if not image_runtime_available():
        log_once(
            "image_runtime_unavailable",
            "[WARN] torch/torchvision is unavailable; image models will be skipped.",
        )
        return None

    slug = guess_slug_from_model_path(model_path)
    model, info2 = get_image_model(model_path, meta)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)

    info_dict = info2 if info2 else {}
    tfm = img_transform_from_info(info_dict)

    in_channels = int(info_dict.get("in_channels", 3))

    try:
        img = Image.open(img_path)
        if in_channels == 1:
            img = img.convert("L")
        else:
            img = img.convert("RGB")
    except Exception as e:
        log_once(
            f"image_open_failed::{slug}",
            f"[{slug}] failed to open image: {img_path} ({e}). "
            "Further image-open-failed logs for this model are suppressed."
        )
        return None

    x = tfm(img).unsqueeze(0).to(dev)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    pred  = int(np.argmax(probs))
    conf  = float(np.max(probs))

    pred_class = None
    if info2 and "classes" in info2:
        try:
            classes_local = list(info2["classes"])
            if 0 <= pred < len(classes_local):
                pred_class = str(classes_local[pred])
        except Exception:
            pred_class = None

    p_true = float("nan"); margin = float("nan"); correct = 0
    true_idx = None
    if info2 and "classes" in info2:
        classes: List[str] = info2["classes"]
        cname_map = {c.lower(): i for i, c in enumerate(classes)}
        parent_names = [img_path.parent.name.lower(),
                        img_path.parent.parent.name.lower() if img_path.parent.parent else ""]
        for nm in parent_names:
            if nm in cname_map:
                true_idx = cname_map[nm]; break
        if true_label_from_meta is not None:
            true_idx = true_label_from_meta
        if true_idx is not None and 0 <= true_idx < len(probs):
            p_true = float(probs[true_idx])
            max_other = float(np.max(np.delete(probs, true_idx))) if len(probs) > 1 else float("nan")
            margin = p_true - max_other if np.isfinite(p_true) and np.isfinite(max_other) else float("nan")
            correct = int(pred == true_idx)

    sc = (2*correct - 1) * conf if np.isfinite(conf) else float("nan")

    log_debug(f"[{slug}] image='{img_path.name}' pred={pred} "
              f"conf={conf:.4f} true_idx={true_idx if true_idx is not None else 'NA'} correct={correct}")

    return {
        "model_name": model_path.name,
        "model_type": "image",
        "slug": slug,
        "record_id": f"{slug}::{to_portable(img_path)}",
        "true_label": int(true_idx) if true_idx is not None else None,
        "pred_label": pred,
        "pred_class": pred_class,
        "confidence": conf,
        "p_true": p_true,
        "margin": margin,
        "sc": sc,
        "correct": correct,
        "input_path": to_portable(img_path),
    }


def _json_safe_value(value: Any) -> Any:
    """Convert runtime values into JSON-safe primitives."""
    if value is None:
        return None
    if isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if np.isnan(value) or np.isinf(value):
            return None
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        f = float(value)
        if np.isnan(f) or np.isinf(f):
            return None
        return f
    if isinstance(value, np.bool_):
        return bool(value)
    if pd.isna(value):
        return None
    return str(value)


def _build_inference_row(*, person_id: str, model_slug: str, res: Dict[str, Any], prefix_map: Dict[str, str]) -> Dict[str, Any]:
    """Build a normalized per-model inference payload row."""
    prefix = prefix_map.get(model_slug, "")
    true_label = _json_safe_value(res.get("true_label"))
    pred_label = _json_safe_value(res.get("pred_label"))

    out: Dict[str, Any] = {
        "person_id": str(person_id),
        "model_slug": str(model_slug),
        "model_prefix": str(prefix),
        "model_name": _json_safe_value(res.get("model_name")),
        "model_type": _json_safe_value(res.get("model_type")),
        "record_id": _json_safe_value(res.get("record_id")),
        "true_label": true_label,
        "pred_label": pred_label,
        "pred_class": _json_safe_value(res.get("pred_class")),
        "confidence": _json_safe_value(res.get("confidence")),
        "p_true": _json_safe_value(res.get("p_true")),
        "margin": _json_safe_value(res.get("margin")),
        "sc": _json_safe_value(res.get("sc")),
        "correct": _json_safe_value(res.get("correct")),
    }

    # Optional model-specific fields.
    if "input_path" in res:
        out["input_path"] = _json_safe_value(res.get("input_path"))

    return out

def choose_datum_for_model(
    mpath: Path,
    manifest_row: pd.Series
) -> Tuple[str, Dict[str, Any]]:
    """Choose the best manifest datum for a specific model file."""
    slug = guess_slug_from_model_path(mpath)
    cols = manifest_row.index.tolist()
    log_debug(f"[{slug}] choose_datum_for_model: scanning manifest fields for mapping")

    if is_tabular_model(mpath):
        pipe, exp = get_tabular_pipe(mpath)
        log_once(
            f"expected::{slug}",
            f"[{slug}] expected_features={len(exp)} "
            f"{('(sample: ' + ', '.join(sorted(list(exp))[:10]) + (' ...' if len(exp)>10 else '') + ')') if exp else '(unknown)'}",
        )

        candidates = []
        for c in [c for c in cols if c.startswith("tab__") and c.endswith("__csv")]:
            if pd.isna(manifest_row[c]):
                continue
            base = c[:-5]
            csv = resolve_manifest_cell_path(manifest_row[c])
            if csv is None:
                continue
            key_col = str(manifest_row.get(base + "__key_col", "PatientID"))
            key_val = manifest_row.get(base + "__key_val")
            tcol    = "Target"
            ridx    = manifest_row.get(base + "__row_index")
            row_index = int(ridx) if pd.notna(ridx) else None

            if pd.isna(key_val):
                try:
                    dfh = pd.read_csv(csv, nrows=1)
                except Exception as e:
                    log_debug(f"[{slug}] header read failed for {csv.name}: {e}")
                try:
                    df = pd.read_csv(csv)
                    if key_col in df.columns and row_index is not None and row_index < len(df):
                        key_val = df.iloc[int(row_index)][key_col]
                        log_debug(f"[{slug}] resolved key_val from row_index: {key_col}={key_val}")
                except Exception as e:
                    log_debug(f"[{slug}] could not resolve key_val via row_index for {csv.name}: {e}")

            if pd.isna(key_val):
                log_debug(f"[{slug}] skipping candidate {csv.name}: missing key_val")
                continue

            score = 0
            try:
                df_cols = set(pd.read_csv(csv, nrows=0).columns.astype(str))
                if exp and exp.issubset(df_cols):
                    score += 100
            except Exception as e:
                log_debug(f"[{slug}] header check failed for {csv.name}: {e}")

            if slug in c:
                score += 10

            candidates.append((score, {
                "csv": csv,
                "key_col": key_col,
                "key_val": key_val,
                "target_col": tcol,
                "row_index": row_index
            }))
            log_debug(
                f"[{slug}] candidate {csv.name} | score={score} | "
                f"key_col={key_col} key_val={key_val} row_index={row_index}"
            )

        if not candidates:
            raise RuntimeError(f"No tabular candidates found in manifest for model '{mpath.name}'.")

        candidates.sort(key=lambda x: -x[0])
        best_score, best = candidates[0]
        log_debug(f"[{slug}] tabular choice: {best['csv'].name} | score={best_score} | key_col={best['key_col']} key_val={best['key_val']} row_index={best['row_index']}")
        if LOG_VERBOSE:
            print_cols_from_csv(best["csv"], f"{slug}::chosen_csv")
        return "tabular", best

    if is_image_model(mpath):
        img_cols = [c for c in cols if c.startswith("img__")]
        for c in img_cols:
            if slug in c and pd.notna(manifest_row[c]) and str(manifest_row[c]).strip():
                imgs = [resolve_manifest_cell_path(x) for x in str(manifest_row[c]).split(";") if x]
                imgs = [p for p in imgs if p is not None]
                if imgs:
                    log_debug(
                        f"[{slug}] image matched by slug: {c} -> "
                        + ", ".join([x.name for x in imgs])
                    )
                    return "image", {"imgs": imgs}
        for c in img_cols:
            if pd.notna(manifest_row[c]) and str(manifest_row[c]).strip():
                imgs = [resolve_manifest_cell_path(x) for x in str(manifest_row[c]).split(";") if x]
                imgs = [p for p in imgs if p is not None]
                if imgs:
                    log_debug(
                        f"[{slug}] image fallback: {c} -> "
                        + ", ".join([x.name for x in imgs])
                    )
                    return "image", {"imgs": imgs}

    raise RuntimeError(f"Could not map model '{mpath.name}' to a manifest datum.")

def main():
    """Generate person model output CSV artifacts from a manifest."""
    import argparse
    p = argparse.ArgumentParser(description="Evaluate ALL people by default and write long+wide metrics CSVs.")
    p.add_argument("--person_manifest", type=str, default=f"artifacts/csv/{PERSON_MANIFEST_CSV}", help="Path to person_manifest.csv")
    p.add_argument("--person_id", type=str, default="", help="If set, evaluate only this person_id")
    p.add_argument(
        "--models_dir",
        type=str,
        default=str(MODELS_DIR),
        help="Root folder that contains models. "
             "This script will pick up .pkl/.joblib/.pt/.pth files directly in that folder "
             "and in the top level of its immediate subdirectories (default ./models)."
    )
    p.add_argument("--out_dir", type=str, default=str(OUTPUT_DIR), help="Where to write CSVs (default ./artifacts/csv)")
    p.add_argument(
        "--allow_missing_target",
        action="store_true",
        help="Allow tabular prediction when target labels are absent. In this mode, only prediction/confidence are populated.",
    )
    p.add_argument("--verbose", action="store_true", help="Enable verbose mapping and diagnostics logs.")
    args = p.parse_args()

    global LOG_VERBOSE
    LOG_VERBOSE = bool(args.verbose)

    out_dir = resolve_output_dir(args.out_dir, default_rel="artifacts/csv")

    manifest_path = resolve_existing_path(args.person_manifest, must_exist=True)
    man = pd.read_csv(manifest_path)
    require_columns(man, ["person_id"], label=PERSON_MANIFEST_CSV)
    if "person_id" not in man.columns:
        raise SystemExit("person_manifest.csv must have a column 'person_id'.")
    log(f"Loaded manifest: {args.person_manifest} shape={man.shape}")
    if LOG_VERBOSE:
        with pd.option_context("display.max_colwidth", 120, "display.width", 160):
            log("Manifest columns preview:")
            print(", ".join(map(str, man.columns.tolist())))

    if args.person_id:
        person_ids = [str(args.person_id)]
        log(f"Evaluating a single person_id={args.person_id}")
    else:
        person_ids = man["person_id"].astype(str).tolist()
        log(f"Evaluating ALL people: count={len(person_ids)}")

    cwd = Path.cwd().resolve()
    root = resolve_existing_path(args.models_dir, must_exist=True)
    log(f"Models root: {root}")
    log_debug(f"[paths] CWD={cwd}")

    if not root.exists():
        raise SystemExit(
            f"Models root directory not found: {root}\n"
            f"Tip: run from your project root or pass --models_dir to point at the folder "
            f"that contains your models with model files."
        )

    model_files: List[Path] = []

    if not image_runtime_available():
        log_warn(
            "torch/torchvision is unavailable in this Python environment; "
            "image models (.pt/.pth) will be ignored."
        )

    for pth in root.iterdir():
        if pth.is_file() and (is_tabular_model(pth) or is_image_model(pth)):
            model_files.append(pth)

    for sub in root.iterdir():
        if sub.is_dir():
            for pth in sub.iterdir():
                if pth.is_file() and (is_tabular_model(pth) or is_image_model(pth)):
                    model_files.append(pth)

    seen = set()
    uniq: List[Path] = []
    for pth in model_files:
        rp = pth.resolve()
        if rp not in seen:
            seen.add(rp)
            uniq.append(pth)
    by_slug: Dict[str, Path] = {}
    for pth in uniq:
        slug = guess_slug_from_model_path(pth)
        prior = by_slug.get(slug)
        if prior is None:
            by_slug[slug] = pth
            continue

        try:
            cand_mtime = pth.stat().st_mtime
        except OSError:
            cand_mtime = -1.0
        try:
            prev_mtime = prior.stat().st_mtime
        except OSError:
            prev_mtime = -1.0

        cand_root_bonus = 1 if pth.parent.resolve() == root.resolve() else 0
        prev_root_bonus = 1 if prior.parent.resolve() == root.resolve() else 0

        if (cand_mtime, cand_root_bonus) > (prev_mtime, prev_root_bonus):
            by_slug[slug] = pth
            kept, dropped = pth, prior
        else:
            kept, dropped = prior, pth

        log_once(
            f"dup_slug::{slug}",
            f"[WARN] Duplicate model slug '{slug}' detected. "
            f"Keeping {to_portable(kept)} and skipping {to_portable(dropped)}",
        )

    model_items: List[Tuple[str, Path]] = sorted(by_slug.items(), key=lambda kv: kv[0])
    model_files = [p for _, p in model_items]

    if len(model_files) == 0:
        raise SystemExit(
            f"No models found under {root}.\n"
            f"Expected to find .pkl/.joblib/.pt/.pth either directly in {root} or in "
            f"the top level of its subdirectories."
        )

    slugs_all = [slug for slug, _ in model_items]
    prefix_map = {slug: f"m{i+1}" for i, slug in enumerate(slugs_all)}
    log(
        f"Found {len(model_files)} unique model slug(s) under {root}: "
        + ", ".join([f"{prefix_map[s]}={s}" for s in slugs_all])
    )
    if LOG_VERBOSE:
        for slug, mp in model_items:
            log(f"[MODEL] {slug} -> {to_portable(mp)}")

    model_artifacts: Dict[str, Tuple[Optional[Dict], Optional[Dict]]] = {}
    for slug, mp in model_items:
        model_artifacts[slug] = find_artifact_jsons(slug)
        mtr, mta = model_artifacts[slug]
        log_debug(f"[ARTIFACTS] {slug}: model={mp.name} metrics.json={'yes' if mtr else 'no'} meta.json={'yes' if mta else 'no'}")

    wide_rows: List[Dict] = []
    inference_rows: List[Dict[str, Any]] = []

    produced_per_model: Dict[str, int] = {slug: 0 for slug in slugs_all}

    for i, pid in enumerate(person_ids, 1):
        row = man.loc[man["person_id"].astype(str)==str(pid)]
        if row.empty:
            log(f"[WARN] person_id='{pid}' not in manifest; skipping.")
            continue
        row = row.iloc[0]

        notnull = {k: v for k, v in row.to_dict().items() if pd.notna(v)}
        if LOG_VERBOSE and (i <= 5 or i % 100 == 0):
            sample_keys = ", ".join(list(notnull.keys())[:12]) + ("..." if len(notnull) > 12 else "")
            log(f"[{i}/{len(person_ids)}] person_id={pid} non-null fields={len(notnull)} sample: {sample_keys}")

        person_results: Dict[str, Dict] = {}

        for slug, mp in model_items:
            metrics, meta = model_artifacts[slug]

            try:
                kind, payload = choose_datum_for_model(mp, row)
            except Exception as e:
                log_once(
                    f"mapping_error::{slug}",
                    f"[{slug}] mapping error for one or more people: {e}. "
                    "Further mapping-error logs for this model are suppressed."
                )
                log_debug(traceback.format_exc())
                continue

            res: Optional[Dict] = None
            if kind == "tabular":
                log_debug(f"[{slug}] TABULAR -> CSV={payload['csv'].name} [{payload['key_col']}={payload['key_val']}] row_index={payload.get('row_index')}")
                try:
                    res = run_tabular_single(
                        mp, metrics,
                        csv_path=payload["csv"],
                        key_col=payload["key_col"],
                        key_val=payload["key_val"],
                        target_col=(metrics or {}).get("target", payload.get("target_col","Target")),
                        row_index=payload.get("row_index"),
                        allow_missing_target=args.allow_missing_target,
                    )
                except Exception as e:
                    log_error(f"[{slug}] ERROR during tabular predict: {e}")
                    log_debug(traceback.format_exc())
                    res = None
            else:
                imgs_payload = list(payload.get("imgs") or [])
                if not imgs_payload:
                    single_img = payload.get("img")
                    if single_img is not None:
                        imgs_payload = [single_img]

                image_results: List[Dict[str, Any]] = []
                for img_path in imgs_payload:
                    log_debug(f"[{slug}] IMAGE -> {img_path.name}")
                    try:
                        one_res = run_image_single(mp, metrics, meta, img_path=img_path)
                    except Exception as e:
                        log_error(f"[{slug}] ERROR during image predict for {img_path.name}: {e}")
                        log_debug(traceback.format_exc())
                        one_res = None

                    if one_res is None:
                        continue

                    one_res["person_id"] = pid
                    inference_rows.append(
                        _build_inference_row(
                            person_id=pid,
                            model_slug=slug,
                            res=one_res,
                            prefix_map=prefix_map,
                        )
                    )
                    image_results.append(one_res)

                if image_results:
                    scored = [
                        x
                        for x in image_results
                        if isinstance(x.get("confidence"), (int, float)) and np.isfinite(float(x.get("confidence")))
                    ]
                    res = max(scored, key=lambda x: float(x.get("confidence"))) if scored else image_results[0]
                    produced_per_model[slug] += len(image_results)
                else:
                    res = None

            if res is not None:
                res["person_id"] = pid
                person_results[slug] = res
                if kind != "image":
                    inference_rows.append(
                        _build_inference_row(
                            person_id=pid,
                            model_slug=slug,
                            res=res,
                            prefix_map=prefix_map,
                        )
                    )
                    produced_per_model[slug] += 1
            else:
                log_once(
                    f"no_result::{slug}",
                    f"[{slug}] produced no result for one or more people (further per-person logs suppressed)."
                )

        metrics_cols = ["confidence","correct","p_true","margin","sc"]
        t_val = row.get("target")
        if pd.isna(t_val):
            yts = [r["true_label"] for r in person_results.values() if r.get("true_label") is not None]
            t_val = yts[0] if yts else None

        wide = {"person_id": pid, "target": t_val}
        for slug in slugs_all:
            pref = prefix_map[slug]
            r = person_results.get(slug)
            for m in metrics_cols:
                wide[f"{pref}_{m}"] = (r.get(m) if r is not None else np.nan)
        wide_rows.append(wide)

    if not wide_rows:
        log("[FATAL] No predictions were produced for any person.")
        for slug in slugs_all:
            log(f"[SUMMARY] {slug}: produced {produced_per_model[slug]} results")
        raise SystemExit("No predictions were produced for any person.")

    df_wide = pd.DataFrame(wide_rows)
    front = ["person_id","target"]
    rest: List[str] = []
    for slug in slugs_all:
        pref = prefix_map[slug]
        for m in ["confidence","correct","p_true","margin","sc"]:
            rest.append(f"{pref}_{m}")
    df_wide = df_wide[front + rest]
    wide_csv = out_dir / PERSON_MODELS_WIDE_CSV
    df_wide.to_csv(wide_csv, index=False)
    log(f"Wrote {wide_csv.resolve()} shape={df_wide.shape}")

    inference_json = out_dir / PERSON_MODEL_INFERENCE_JSON
    with open(inference_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "row_count": int(len(inference_rows)),
                "rows": inference_rows,
            },
            f,
            indent=2,
        )
    log(f"Wrote {inference_json.resolve()} rows={len(inference_rows)}")

    with open(out_dir / PERSON_PREFIX_MAP_JSON, "w") as f:
        json.dump({v: k for k,v in prefix_map.items()}, f, indent=2)
    log(f"Saved {PERSON_PREFIX_MAP_JSON}.")

    produced_total = int(sum(produced_per_model.values()))
    produced_models = int(sum(1 for v in produced_per_model.values() if v > 0))
    log(
        f"[SUMMARY] model_outputs total={produced_total} "
        f"across {produced_models}/{len(slugs_all)} model(s)"
    )

    if LOG_VERBOSE:
        for slug in slugs_all:
            log(f"[SUMMARY] {slug}: produced {produced_per_model[slug]} results")

    prefixes = [prefix_map[s] + "_" for s in slugs_all]
    summarize_nonnull(df_wide, prefixes)

    if LOG_VERBOSE:
        with pd.option_context("display.max_colwidth", 120, "display.width", 180):
            log("Wide preview:\n" + df_wide.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
