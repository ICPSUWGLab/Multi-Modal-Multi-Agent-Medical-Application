#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, norm, t

from artifact_contracts import (
    CVAR_GLOBAL_PLOT_PNG,
    CVAR_MODEL_PLOT_PNG,
    CVAR_SUMMARY_CSV,
    CVAR_SUMMARY_JSON,
    PERSON_MODELS_WIDE_CSV,
    detect_model_metric_columns,
    require_columns,
)
from path_policy import resolve_existing_path, resolve_output_dir


ALLOWED_METRIC_SUFFIXES = ["confidence", "correct", "p_true", "margin", "sc"]


def log(msg: str) -> None:
    """Print a timestamped log message."""
    from time import strftime

    print(f"[{strftime('%H:%M:%S')}] {msg}")


def parse_alphas(text: str) -> List[float]:
    """Parse and validate CVaR alpha values."""
    parts = [p.strip() for p in str(text).split(",") if p.strip()]
    if not parts:
        raise SystemExit("--alphas must contain at least one value in (0,1).")
    vals: List[float] = []
    for p in parts:
        a = float(p)
        if not (0.0 < a < 1.0):
            raise SystemExit(f"Invalid alpha '{p}'. Expected value in (0,1).")
        vals.append(a)
    return sorted(set(vals), reverse=True)


def parse_clip_quantiles(text: str) -> Tuple[float, float]:
    """Parse and validate low/high x-axis clipping quantiles."""
    parts = [p.strip() for p in str(text).split(",") if p.strip()]
    if len(parts) != 2:
        raise SystemExit("--x_clip_quantiles must be two comma-separated values in [0,1], e.g. 0.005,0.995")
    lo, hi = float(parts[0]), float(parts[1])
    if not (0.0 <= lo < hi <= 1.0):
        raise SystemExit("--x_clip_quantiles must satisfy 0 <= lo < hi <= 1")
    return float(lo), float(hi)


def parse_metric_suffixes(text: str) -> List[str]:
    """Parse metric suffix inputs and expand the special 'all' value."""
    parts = [p.strip().lower() for p in str(text).split(",") if p.strip()]
    if not parts:
        raise SystemExit("--metric_suffix must contain at least one value.")

    if len(parts) == 1 and parts[0] == "all":
        return list(ALLOWED_METRIC_SUFFIXES)

    out: List[str] = []
    seen = set()
    for p in parts:
        if p not in ALLOWED_METRIC_SUFFIXES:
            raise SystemExit(
                f"Unsupported metric suffix '{p}'. "
                f"Expected one of: {', '.join(ALLOWED_METRIC_SUFFIXES)} or 'all'."
            )
        if p in seen:
            continue
        seen.add(p)
        out.append(p)
    return out


def empirical_var_cvar(losses: np.ndarray, alpha: float) -> Tuple[float, float]:
    """Compute empirical VaR and CVaR for a loss vector."""
    if losses.size == 0:
        return float("nan"), float("nan")
    var = float(np.quantile(losses, 1.0 - alpha))
    tail = losses[losses >= var]
    if tail.size == 0:
        return var, var
    cvar = float(np.mean(tail))
    return var, cvar


def fit_normal(losses: np.ndarray) -> Tuple[float, float]:
    """Fit a normal distribution to loss values."""
    if losses.size < 1:
        return float("nan"), float("nan")
    if losses.size == 1:
        return float(losses[0]), float("nan")
    mu, sigma = norm.fit(losses)
    return float(mu), float(sigma)


def fit_student_t(losses: np.ndarray) -> Tuple[float, float, float]:
    """Fit a Student-t distribution to loss values."""
    if losses.size < 2:
        return float("nan"), float("nan"), float("nan")
    try:
        nu, loc, scale = t.fit(losses)
        return float(nu), float(loc), float(scale)
    except Exception:
        return float("nan"), float("nan"), float("nan")


def normal_var_cvar(mu: float, sigma: float, alpha: float) -> Tuple[float, float]:
    """Compute parametric normal VaR and CVaR."""
    if not np.isfinite(mu) or not np.isfinite(sigma) or sigma <= 0:
        return float("nan"), float("nan")
    z = norm.ppf(1.0 - alpha)
    var = mu + sigma * z
    cvar = mu + sigma * norm.pdf(z) / alpha
    return float(var), float(cvar)


def student_var_cvar(nu: float, loc: float, scale: float, alpha: float) -> Tuple[float, float]:
    """Compute parametric Student-t VaR and CVaR."""
    if not (np.isfinite(nu) and np.isfinite(loc) and np.isfinite(scale)):
        return float("nan"), float("nan")
    if nu <= 1 or scale <= 0:
        return float("nan"), float("nan")
    z = t.ppf(1.0 - alpha, nu)
    var = loc + scale * z
    cvar = loc + scale * ((nu + z * z) / (nu - 1.0)) * (t.pdf(z, nu) / alpha)
    return float(var), float(cvar)


def json_safe(x: Any) -> Any:
    """Convert values into JSON structures."""
    if isinstance(x, dict):
        return {str(k): json_safe(v) for k, v in x.items()}
    if isinstance(x, list):
        return [json_safe(v) for v in x]
    if isinstance(x, tuple):
        return [json_safe(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        xf = float(x)
        return xf if np.isfinite(xf) else None
    return x


def summarize_scope(
    losses: np.ndarray,
    *,
    scope: str,
    model_prefix: str,
    column: str,
    alphas: List[float],
) -> List[Dict[str, Any]]:
    """Build VaR and CVaR summary rows for one scope."""
    rows: List[Dict[str, Any]] = []
    mu_n, sigma_n = fit_normal(losses)
    nu_t, mu_t, sigma_t = fit_student_t(losses)
    for alpha in alphas:
        var_emp, cvar_emp = empirical_var_cvar(losses, alpha)
        var_n, cvar_n = normal_var_cvar(mu_n, sigma_n, alpha)
        var_t, cvar_t = student_var_cvar(nu_t, mu_t, sigma_t, alpha)
        rows.append(
            {
                "scope": scope,
                "model_prefix": model_prefix,
                "column": column,
                "n": int(losses.size),
                "alpha": float(alpha),
                "var_empirical": var_emp,
                "cvar_empirical": cvar_emp,
                "var_normal": var_n,
                "cvar_normal": cvar_n,
                "var_student_t": var_t,
                "cvar_student_t": cvar_t,
                "fit_normal_mu": mu_n,
                "fit_normal_sigma": sigma_n,
                "fit_t_nu": nu_t,
                "fit_t_mu": mu_t,
                "fit_t_sigma": sigma_t,
            }
        )
    return rows


def compute_summary_for_metric(
    df: pd.DataFrame,
    *,
    metric_cols: List[str],
    metric_suffix: str,
    alphas: List[float],
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Compute model and global CVaR summaries for one metric suffix."""
    rows: List[Dict[str, Any]] = []
    global_chunks: List[np.ndarray] = []

    for col in metric_cols:
        s = pd.to_numeric(df[col], errors="coerce")
        vals = s.dropna().to_numpy(dtype=float)
        if vals.size < 1:
            log(f"[WARN] skipping {col}: no non-null points")
            continue

        losses = -vals
        global_chunks.append(losses)
        model_prefix = str(col).split("_")[0]
        rows.extend(
            summarize_scope(
                losses,
                scope="model",
                model_prefix=model_prefix,
                column=str(col),
                alphas=alphas,
            )
        )

    if not global_chunks:
        raise SystemExit(f"No valid metric values found to compute CVaR for suffix '{metric_suffix}'.")

    global_losses = np.concatenate(global_chunks)
    rows.extend(
        summarize_scope(
            global_losses,
            scope="global",
            model_prefix="all",
            column=f"all_*_{metric_suffix}",
            alphas=alphas,
        )
    )

    summary = pd.DataFrame(rows)
    summary = summary.sort_values(["scope", "model_prefix", "alpha"], ascending=[True, True, False])
    return summary, global_losses


def plot_global_distribution(
    losses: np.ndarray,
    summary: pd.DataFrame,
    alphas: List[float],
    out_png: Path,
    *,
    bins: int,
    x_clip_quantiles: Tuple[float, float],
    add_kde: bool,
    annotate_top_k: int,
) -> None:
    """Plot and save loss distribution diagnostics."""
    if losses.size == 0:
        return

    q_lo, q_hi = x_clip_quantiles
    clipped = (q_lo > 0.0) or (q_hi < 1.0)
    if clipped:
        x_min, x_max = np.quantile(losses, [q_lo, q_hi]).astype(float)
    else:
        x_min = float(np.nanmin(losses))
        x_max = float(np.nanmax(losses))

    if not (np.isfinite(x_min) and np.isfinite(x_max)):
        x_min = float(np.nanmin(losses))
        x_max = float(np.nanmax(losses))

    fig, ax = plt.subplots(figsize=(10, 6))
    if x_max <= x_min:
        x_max = x_min + 1e-6

    view = losses[(losses >= x_min) & (losses <= x_max)]
    if view.size < 3:
        view = losses
        x_min = float(np.nanmin(losses))
        x_max = float(np.nanmax(losses))
        if x_max <= x_min:
            x_max = x_min + 1e-6

    hist_label = "Empirical loss"
    if clipped:
        hist_label = f"Empirical loss (q{q_lo:g}..q{q_hi:g})"

    ax.hist(
        view,
        bins=bins,
        density=True,
        alpha=0.45,
        color="gold",
        edgecolor="white",
        linewidth=0.4,
        label=hist_label,
    )

    x = np.linspace(x_min - 0.25, x_max + 0.25, 1200)

    if add_kde and losses.size >= 10:
        try:
            kde = gaussian_kde(losses)
            ax.plot(x, kde(x), color="black", lw=1.7, alpha=0.9, label="KDE")
        except Exception as ex:
            log(f"[WARN] KDE overlay skipped: {ex}")

    global_rows = summary[summary["scope"] == "global"]
    if not global_rows.empty:
        r0 = global_rows.iloc[0]
        mu_n = float(r0["fit_normal_mu"])
        sigma_n = float(r0["fit_normal_sigma"])
        if np.isfinite(mu_n) and np.isfinite(sigma_n) and sigma_n > 0:
            ax.plot(x, norm.pdf(x, mu_n, sigma_n), "b--", lw=2.0, label="Normal fit")

        nu_t = float(r0["fit_t_nu"])
        mu_t = float(r0["fit_t_mu"])
        sigma_t = float(r0["fit_t_sigma"])
        if np.isfinite(nu_t) and np.isfinite(mu_t) and np.isfinite(sigma_t) and sigma_t > 0:
            ax.plot(x, t.pdf(x, nu_t, mu_t, sigma_t), "r-", lw=2.0, label="Student-t fit")

        for a in alphas:
            hit = global_rows[np.isclose(global_rows["alpha"].to_numpy(dtype=float), float(a))]
            if hit.empty:
                continue
            cvar_emp = float(hit.iloc[0]["cvar_empirical"])
            if np.isfinite(cvar_emp):
                ax.axvline(cvar_emp, lw=1.8, linestyle="-", label=f"Empirical CVaR Î±={a:g}")

    if annotate_top_k > 0 and alphas:
        offender_alpha = float(min(alphas))
        model_rows = summary[(summary["scope"] == "model") & np.isclose(summary["alpha"].to_numpy(dtype=float), offender_alpha)]
        if not model_rows.empty:
            offenders = model_rows.sort_values("cvar_empirical", ascending=False).head(int(annotate_top_k))
            lines = [
                f"{str(r['model_prefix'])}: {float(r['cvar_empirical']):.3f}"
                for _, r in offenders.iterrows()
                if np.isfinite(float(r["cvar_empirical"]))
            ]
            if lines:
                ax.text(
                    0.985,
                    0.985,
                    f"Top offenders (Î±={offender_alpha:g})\n" + "\n".join(lines),
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=8.5,
                    bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "#888", "boxstyle": "round,pad=0.35"},
                )

    ax.set_title("CVaR loss distribution (global)")
    ax.set_xlabel("Loss (-metric)")
    ax.set_ylabel("Density")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_model_bars(summary: pd.DataFrame, alpha: float, out_png: Path, *, annotate_top_k: int) -> None:
    """Plot and save model empirical CVaR bars."""
    rows = summary[(summary["scope"] == "model") & np.isclose(summary["alpha"].to_numpy(dtype=float), float(alpha))]
    if rows.empty:
        return

    rows = rows.sort_values("cvar_empirical", ascending=False)
    labels = rows["model_prefix"].astype(str).tolist()
    vals = rows["cvar_empirical"].to_numpy(dtype=float)

    top_k = min(max(0, int(annotate_top_k)), len(labels))
    colors = ["#C44E52" if i < top_k else "#4472C4" for i in range(len(labels))]
    offender_set = set(labels[:top_k])

    fig, ax = plt.subplots(figsize=(10, max(4, 0.4 * len(labels))))
    bars = ax.barh(labels[::-1], vals[::-1], color=colors[::-1])
    ax.set_title(f"Empirical CVaR by model (alpha={alpha:g})")
    ax.set_xlabel("CVaR loss")
    ax.grid(True, axis="x", alpha=0.25)

    x_pad = 0.015 * max(1.0, float(np.nanmax(np.abs(vals))))
    for bar, val, model_name in zip(bars, vals[::-1], labels[::-1]):
        if not np.isfinite(val):
            continue
        y = bar.get_y() + bar.get_height() / 2.0
        x = val + x_pad if val >= 0 else val - x_pad
        ha = "left" if val >= 0 else "right"
        is_offender = model_name in offender_set
        color = "#7A1E1E" if is_offender else "#333"
        ax.text(x, y, f"{val:.3f}", va="center", ha=ha, fontsize=8.5, color=color)

    if top_k > 0:
        offender_lines = [f"{labels[i]} ({vals[i]:.3f})" for i in range(top_k)]
        ax.text(
            0.985,
            0.02,
            "Top offenders\n" + "\n".join(offender_lines),
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.5,
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "#888", "boxstyle": "round,pad=0.35"},
        )

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for CVaR reporting."""
    p = argparse.ArgumentParser(description="Compute empirical/parametric VaR & CVaR from person_models_wide model metrics.")
    p.add_argument("--csv", default=f"artifacts/csv/{PERSON_MODELS_WIDE_CSV}", help="Input person_models_wide.csv path.")
    p.add_argument("--out_dir", default="artifacts/cvar", help="Output directory for CVaR outputs.")
    p.add_argument(
        "--metric_suffix",
        default="all",
        help=(
            "Metric suffix from mN_<metric> columns to use as the return signal. "
            "Accepts one value, comma-separated values, or 'all'."
        ),
    )
    p.add_argument("--alphas", default="0.10,0.05,0.01", help="Comma-separated tail probabilities in (0,1).")
    p.add_argument("--bins", type=int, default=30, help="Histogram bins for global plot (lower is smoother).")
    p.add_argument(
        "--x_clip_quantiles",
        default="0.005,0.995",
        help="Low,high quantiles for global plot x-range (set 0,1 to disable clipping).",
    )
    p.add_argument("--no_kde", action="store_true", help="Disable KDE overlay in the global distribution plot.")
    p.add_argument(
        "--annotate_top_k",
        type=int,
        default=10,
        help="Annotate top-K offender models on the global/model plots (set 0 to disable).",
    )
    p.add_argument("--no_plots", action="store_true", help="Skip writing plots.")
    return p.parse_args()


def main() -> None:
    """Run CVaR analysis and write summary artifacts."""
    args = parse_args()
    alphas = parse_alphas(args.alphas)
    x_clip_quantiles = parse_clip_quantiles(args.x_clip_quantiles)
    metric_suffixes = parse_metric_suffixes(args.metric_suffix)
    annotate_top_k = max(0, int(args.annotate_top_k))

    csv_path = resolve_existing_path(args.csv, must_exist=True)
    out_dir = resolve_output_dir(args.out_dir, default_rel="artifacts/cvar")

    df = pd.read_csv(csv_path)
    require_columns(df, ["person_id"], label=PERSON_MODELS_WIDE_CSV)
    metric_cols_all = detect_model_metric_columns(df)

    log(f"Input CSV={csv_path}")
    log(f"Metric suffixes={metric_suffixes}")
    log(f"Alphas={alphas}")
    log(f"Plot x-clip quantiles={x_clip_quantiles}; KDE={'off' if args.no_kde else 'on'}")
    log(f"Annotating top offender models: top_k={annotate_top_k}")

    processed = 0
    for metric_suffix in metric_suffixes:
        metric_cols = [c for c in metric_cols_all if str(c).endswith(f"_{metric_suffix}")]
        if not metric_cols:
            log(
                f"[WARN] No columns ending in _{metric_suffix} found in {csv_path}. "
                f"Detected metric columns sample: {metric_cols_all[:12]}"
            )
            continue

        log(f"Processing metric suffix '{metric_suffix}' across {len(metric_cols)} columns")
        summary, global_losses = compute_summary_for_metric(
            df,
            metric_cols=metric_cols,
            metric_suffix=metric_suffix,
            alphas=alphas,
        )

        metric_out_dir = out_dir if len(metric_suffixes) == 1 else (out_dir / metric_suffix)
        metric_out_dir.mkdir(parents=True, exist_ok=True)

        summary_csv = metric_out_dir / CVAR_SUMMARY_CSV
        summary.to_csv(summary_csv, index=False)
        log(f"Wrote {summary_csv}")

        summary_json = metric_out_dir / CVAR_SUMMARY_JSON
        payload = {
            "input_csv": str(csv_path),
            "metric_suffix": metric_suffix,
            "alphas": alphas,
            "rows": summary.to_dict(orient="records"),
        }
        with open(summary_json, "w", encoding="utf-8") as f:
            json.dump(json_safe(payload), f, indent=2)
        log(f"Wrote {summary_json}")

        if not args.no_plots:
            global_plot = metric_out_dir / CVAR_GLOBAL_PLOT_PNG
            plot_global_distribution(
                global_losses,
                summary,
                alphas,
                global_plot,
                bins=max(5, int(args.bins)),
                x_clip_quantiles=x_clip_quantiles,
                add_kde=(not args.no_kde),
                annotate_top_k=annotate_top_k,
            )
            log(f"Wrote {global_plot}")

            model_plot = metric_out_dir / CVAR_MODEL_PLOT_PNG
            plot_model_bars(summary, alphas[0], model_plot, annotate_top_k=annotate_top_k)
            log(f"Wrote {model_plot}")

        processed += 1

    if processed == 0:
        raise SystemExit("No metric suffixes were processed successfully.")

    log(f"Done. CVaR outputs in: {out_dir.resolve()} (processed {processed} metric suffixes)")


if __name__ == "__main__":
    main()

