#!/usr/bin/env python3
from __future__ import annotations

import re
from typing import List

import pandas as pd


PERSON_MANIFEST_CSV = "person_manifest.csv"
MANIFEST_COVERAGE_CSV = "manifest_coverage.csv"
PERSON_MODELS_WIDE_CSV = "person_models_wide.csv"
PERSON_PREFIX_MAP_JSON = "person_model_prefix_map.json"
PERSON_MODEL_INFERENCE_JSON = "person_model_inference.json"
TABULAR_METRICS_JSON = "metrics.json"
TABULAR_CALIBRATION_JSON = "calibration_data.json"
RELIABILITY_PLOT_PNG = "reliability.png"
CVAR_SUMMARY_CSV = "cvar_summary.csv"
CVAR_SUMMARY_JSON = "cvar_summary.json"
CVAR_GLOBAL_PLOT_PNG = "cvar_distribution_global.png"
CVAR_MODEL_PLOT_PNG = "cvar_empirical_by_model.png"


def require_columns(df: pd.DataFrame, required: List[str], *, label: str) -> None:
    """Validate that required columns exist in a DataFrame."""
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SystemExit(f"[{label}] missing required column(s): {missing}")


def detect_model_metric_columns(df: pd.DataFrame) -> List[str]:
    """Return sorted model metric columns matching the expected naming pattern."""
    pat = re.compile(r"^m\d+_(confidence|correct|p_true|margin|sc)$")
    return sorted([c for c in df.columns if pat.match(str(c))])

