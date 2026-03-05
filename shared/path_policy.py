#!/usr/bin/env python3
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional


SCRIPT_DIR = Path(__file__).resolve().parent
MODELS_EVAL_DIR = SCRIPT_DIR.parent
WORKSPACE_ROOT = MODELS_EVAL_DIR.parent.parent


def _unique_paths(paths: Iterable[Path]) -> List[Path]:
    """Return unique resolved paths while preserving order."""
    out: List[Path] = []
    seen: set[str] = set()
    for p in paths:
        k = str(p.resolve())
        if k in seen:
            continue
        seen.add(k)
        out.append(p.resolve())
    return out


def candidate_roots(extra_roots: Optional[Iterable[Path]] = None) -> List[Path]:
    """Return existing candidate root directories for path resolution."""
    cwd = Path.cwd().resolve()
    roots = [
        cwd,
        MODELS_EVAL_DIR,
        SCRIPT_DIR,
        WORKSPACE_ROOT,
        WORKSPACE_ROOT / "Summer2025" / "models_eval",
    ]
    if extra_roots:
        roots.extend(Path(p).resolve() for p in extra_roots)
    return [r for r in _unique_paths(roots) if r.exists()]


def to_portable(path: Path) -> str:
    """Convert a path to a forward-slash string."""
    return str(path).replace("\\", "/")


def resolve_existing_path(
    raw_path: str | Path,
    *,
    must_exist: bool = True,
    extra_roots: Optional[Iterable[Path]] = None,
) -> Path:
    """Resolve a path against known roots and optionally require existence."""
    raw = Path(str(raw_path).strip()).expanduser()

    candidates: List[Path] = []
    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.append(Path.cwd() / raw)
        for root in candidate_roots(extra_roots):
            candidates.append(root / raw)

    if raw.suffix == "":
        with_suffix = []
        for c in candidates:
            with_suffix.extend([c.with_suffix(".csv"), c.with_suffix(".zip")])
        candidates.extend(with_suffix)

    for c in _unique_paths(candidates):
        if c.exists():
            return c

    if must_exist:
        raise FileNotFoundError(f"Path not found: {raw_path}")
    return _unique_paths(candidates)[0]


def resolve_output_dir(raw_out_dir: str | Path, *, default_rel: str) -> Path:
    """Resolve and create an output directory."""
    text = str(raw_out_dir).strip()
    if text:
        p = Path(text).expanduser()
        if p.is_absolute():
            out = p
        else:
            out = (Path.cwd() / p)
            if not out.parent.exists() and not out.exists():
                out = MODELS_EVAL_DIR / p
    else:
        out = MODELS_EVAL_DIR / default_rel

    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    return out


@dataclass(frozen=True)
class ArtifactLayout:
    root: Path
    csv: Path
    plots: Path
    figures: Path


def resolve_artifact_layout(raw_out_dir: str | Path, *, default_rel: str = "artifacts") -> ArtifactLayout:
    """Resolve and create the standard artifact directory layout."""
    root = resolve_output_dir(raw_out_dir, default_rel=default_rel)
    csv = root / "csv"
    plots = root / "plots"
    figures = root / "figures"
    csv.mkdir(parents=True, exist_ok=True)
    plots.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    return ArtifactLayout(root=root, csv=csv, plots=plots, figures=figures)


def resolve_model_output_path(source_path: str | Path, model_stem: str, suffix: str) -> Path:
    """Build an output path for a model artifact next to its source input."""
    src = resolve_existing_path(source_path, must_exist=True)
    parent = src.parent
    parent.mkdir(parents=True, exist_ok=True)
    return parent / f"{model_stem}{suffix}"

