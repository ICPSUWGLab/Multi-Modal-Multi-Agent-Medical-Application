#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pipeline.web_inference_orchestrator import (
    WebInferenceConfig,
    run_upload_inference_from_paths,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Run upload-style inference from 2 CSV files + 2 image inputs using pretrained models, "
            "then produce CVaR and pretrained BN inference artifacts."
        )
    )
    p.add_argument("--csv1", default="", help="(Legacy) Path to first tabular CSV.")
    p.add_argument("--csv2", default="", help="(Legacy) Path to second tabular CSV.")
    p.add_argument("--img1", default="", help="(Legacy) Path to first image input.")
    p.add_argument("--img2", default="", help="(Legacy) Path to second image input.")

    p.add_argument(
        "--csv",
        dest="csv_paths",
        action="append",
        default=[],
        help="CSV upload path. Repeat this flag to provide multiple CSV inputs.",
    )
    p.add_argument(
        "--img",
        dest="image_paths",
        action="append",
        default=[],
        help="Image upload path (file or ZIP). Repeat this flag to provide multiple image inputs.",
    )
    p.add_argument("--person_id", default="", help="Optional explicit person_id override.")

    p.add_argument(
        "--python",
        default=(sys.executable or "python"),
        help="Python executable used for subprocess scripts (defaults to current interpreter).",
    )
    p.add_argument("--models_dir", default="models", help="Pretrained models root.")
    p.add_argument("--bn_model", default="artifacts/bn/bn_model.pkl", help="Pretrained BN model pickle path.")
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
    p.add_argument(
        "--json_out",
        default="",
        help="Optional path to write result JSON. If omitted, prints to stdout only.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = WebInferenceConfig(
        python_exe=args.python,
        models_dir=args.models_dir,
        bn_model=args.bn_model,
        bn_reference_csv=args.bn_reference_csv,
        requests_root=args.requests_root,
    )

    csv_paths = list(args.csv_paths or [])
    image_paths = list(args.image_paths or [])

    if args.csv1.strip():
        csv_paths.append(args.csv1.strip())
    if args.csv2.strip():
        csv_paths.append(args.csv2.strip())
    if args.img1.strip():
        image_paths.append(args.img1.strip())
    if args.img2.strip():
        image_paths.append(args.img2.strip())

    if not csv_paths and not image_paths:
        raise SystemExit("Provide at least one --csv or --img input (or legacy --csv1/--img1 flags).")

    result = run_upload_inference_from_paths(
        csv_paths=csv_paths,
        image_paths=image_paths,
        config=cfg,
        person_id=(args.person_id.strip() or None),
    )

    text = json.dumps(result, indent=2)
    if args.json_out.strip():
        out_path = Path(args.json_out).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

