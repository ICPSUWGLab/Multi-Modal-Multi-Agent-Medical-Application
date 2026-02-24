#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple, Dict
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from artifact_contracts import PERSON_MODELS_WIDE_CSV, detect_model_metric_columns, require_columns
from path_policy import resolve_existing_path, resolve_output_dir

def log(msg: str) -> None:
    """Print a timestamped log message."""
    from time import strftime
    print(f"[{strftime('%H:%M:%S')}] {msg}")

def print_cols(df: pd.DataFrame, name: str, limit: int = 60) -> None:
    """Log DataFrame shape and a preview of column names."""
    cols = list(map(str, df.columns.tolist()))
    sample = ", ".join(cols[:limit])
    suffix = "" if len(cols) <= limit else f", ... (+{len(cols)-limit} more)"
    log(f"[{name}] shape={df.shape} | columns({len(cols)}): {sample}{suffix}")

def _cramers_v_bias_corrected(table: pd.DataFrame) -> float:
    """Bias-corrected CramÃ©r's V (Bergsma 2013)."""
    obs = table.values.astype(float)
    n = obs.sum()
    if n == 0:
        return np.nan
    rows, cols = obs.shape
    row_sums = obs.sum(axis=1, keepdims=True)
    col_sums = obs.sum(axis=0, keepdims=True)
    expected = row_sums @ col_sums / n
    with np.errstate(divide="ignore", invalid="ignore"):
        chi2 = np.nansum((obs - expected) ** 2 / expected)
    phi2 = chi2 / n
    r_correct = rows - ((rows - 1) ** 2) / (n - 1) if n > 1 else rows
    c_correct = cols - ((cols - 1) ** 2) / (n - 1) if n > 1 else cols
    phi2_corr = max(0.0, phi2 - ((cols - 1) * (rows - 1)) / (n - 1)) if n > 1 else 0.0
    denom = max(1e-12, min(c_correct - 1, r_correct - 1))
    return float(np.sqrt(phi2_corr / denom))

def correlation_ratio(categories: pd.Series, values: pd.Series) -> float:
    """Î· (eta): strength of association of a categorical on a continuous."""
    if len(categories) != len(values):
        return np.nan
    s = pd.Series(categories).astype("category")
    y = pd.to_numeric(values, errors="coerce").astype(float)
    mask = s.notna() & np.isfinite(y)
    s = s[mask]; y = y[mask]
    if len(y) == 0:
        return np.nan
    codes = s.cat.codes.values
    k = len(s.cat.categories)
    if k < 2:
        return np.nan
    group_means = np.array([y[codes == i].mean() for i in range(k)])
    n_group = np.array([np.sum(codes == i) for i in range(k)], dtype=float)
    y_mean = (group_means * n_group).sum() / n_group.sum()
    ss_between = (n_group * (group_means - y_mean) ** 2).sum()
    ss_total = ((y - y_mean) ** 2).sum()
    return float(np.sqrt(ss_between / ss_total)) if ss_total > 0 else np.nan

def split_types(
    df: pd.DataFrame,
    treat_bool_as_categorical: bool = True,
) -> Tuple[List[str], List[str]]:
    """Split columns into numeric and categorical groups."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in df.columns if c not in numeric_cols]

    if treat_bool_as_categorical:
        moved: List[str] = []
        for c in numeric_cols[:]:
            s = df[c].dropna()
            if pd.api.types.is_bool_dtype(df[c]) or (len(s) > 0 and set(pd.unique(s)) <= {0, 1}):
                numeric_cols.remove(c)
                categorical_cols.append(c)
                moved.append(c)
        if moved:
            log(f"Moved {len(moved)} binary/boolean column(s) to categorical: {', '.join(moved[:20])}"
                f"{' ...' if len(moved) > 20 else ''}")
    return numeric_cols, categorical_cols

def numeric_corr(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute Pearson and Spearman correlations for numeric columns."""
    nums = df.select_dtypes(include=[np.number])
    if nums.shape[1] == 0:
        return pd.DataFrame(), pd.DataFrame()

    ok = []
    dropped = []
    for c in nums.columns:
        s = nums[c].dropna()
        if len(s) >= 2 and s.std(ddof=0) > 0:
            ok.append(c)
        else:
            dropped.append(c)
    if dropped:
        log(f"Dropping {len(dropped)} numeric column(s) with all-NaN or zero variance: "
            + ", ".join(dropped[:20]) + (" ..." if len(dropped) > 20 else ""))
    nums = nums[ok]
    if nums.shape[1] == 0:
        return pd.DataFrame(), pd.DataFrame()

    return nums.corr(method="pearson"), nums.corr(method="spearman")

def cramers_v_matrix(df: pd.DataFrame, cat_cols: List[str]) -> pd.DataFrame:
    """Compute a pairwise Cramer's V matrix for categorical columns."""
    n = len(cat_cols)
    out = pd.DataFrame(np.eye(n), index=cat_cols, columns=cat_cols, dtype=float)
    for i, a in enumerate(cat_cols):
        for j, b in enumerate(cat_cols):
            if j <= i:
                continue
            tab = pd.crosstab(df[a].astype("category"), df[b].astype("category"))
            v = _cramers_v_bias_corrected(tab)
            out.loc[a, b] = v
            out.loc[b, a] = v
    return out

def mixed_assoc_matrix(df: pd.DataFrame, num_cols: List[str], cat_cols: List[str]) -> pd.DataFrame:
    """
    Symmetric association matrix across ALL columns using:
      - |Spearman| for numeric-numeric
      - CramÃ©r's V for categorical-categorical
      - Correlation ratio (Î·) for categorical-numeric
    """
    cols = num_cols + cat_cols
    m = pd.DataFrame(np.eye(len(cols)), index=cols, columns=cols, dtype=float)

    if len(num_cols) >= 2:
        rho = df[num_cols].corr(method="spearman").abs()
        m.loc[num_cols, num_cols] = rho.values

    if len(cat_cols) >= 2:
        vmat = cramers_v_matrix(df, cat_cols)
        m.loc[cat_cols, cat_cols] = vmat.values

    for c in cat_cols:
        for x in num_cols:
            eta = correlation_ratio(df[c], df[x])
            m.loc[c, x] = eta
            m.loc[x, c] = eta
    return m

def plot_heatmap(mat: pd.DataFrame, title: str, out_png: Path) -> None:
    """Plot and save a heatmap for an association matrix."""
    if mat.empty:
        log(f"[plot] Skipped '{title}' (empty matrix).")
        return
    fig, ax = plt.subplots(figsize=(max(6, 0.4 * len(mat.columns)), max(5, 0.4 * len(mat.index))))
    im = ax.imshow(mat.values, aspect="auto")
    ax.set_xticks(range(len(mat.columns))); ax.set_xticklabels(mat.columns, rotation=90)
    ax.set_yticks(range(len(mat.index)));  ax.set_yticklabels(mat.index)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.03)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    fig.show()
    plt.close(fig)
    log(f"[plot] Wrote {out_png}")

def parse_args():
    """Parse CLI arguments for correlation matrix generation."""
    p = argparse.ArgumentParser(description="Build correlation/association matrices and heatmaps.")

    p.add_argument("--csv", default=f"artifacts/csv/{PERSON_MODELS_WIDE_CSV}", help="Input CSV path.")
    p.add_argument("--out_dir", default="artifacts/corr_matrix", help="Where to write outputs.")
    p.add_argument("--target_col", default="", help="(Optional) target column for importance table.")
    p.add_argument("--drop_cols", default="", help="Comma-separated columns to drop (e.g., ids).")

    g = p.add_mutually_exclusive_group()
    g.add_argument("--treat_bool_as_categorical", dest="treat_bool_as_categorical",
                   action="store_true", help="Treat 0/1 and bool as categorical (default).")
    g.add_argument("--no-bool-as-categorical", dest="treat_bool_as_categorical",
                   action="store_false", help="Do not special-case 0/1 and bool.")
    p.set_defaults(treat_bool_as_categorical=True)

    return p.parse_args()

def main():
    """Build and save correlation and association artifacts."""
    args = parse_args()
    inp = resolve_existing_path(args.csv, must_exist=True)
    out_dir = resolve_output_dir(args.out_dir, default_rel="artifacts/corr_matrix")

    df = pd.read_csv(inp)
    require_columns(df, ["person_id", "target"], label=PERSON_MODELS_WIDE_CSV)
    metric_cols = detect_model_metric_columns(df)
    if not metric_cols:
        log("[WARN] No model metric columns matching mN_{confidence,correct,p_true,margin,sc} were found.")
    log(f"Loaded {inp} rows={len(df)} cols={df.shape[1]}")
    print_cols(df, inp.name)

    if args.drop_cols.strip():
        drops = [c.strip() for c in args.drop_cols.split(",") if c.strip()]
        keep = [c for c in df.columns if c not in drops]
        log(f"Dropping columns: {drops}")
        df = df[keep]

    num_cols, cat_cols = split_types(df, treat_bool_as_categorical=args.treat_bool_as_categorical)
    log(f"Detected numeric={len(num_cols)} categorical={len(cat_cols)}")
    if num_cols: log("Numeric sample: " + ", ".join(num_cols[:15]) + (" ..." if len(num_cols) > 15 else ""))
    if cat_cols: log("Categorical sample: " + ", ".join(cat_cols[:15]) + (" ..." if len(cat_cols) > 15 else ""))

    pearson, spearman = numeric_corr(df[num_cols]) if num_cols else (pd.DataFrame(), pd.DataFrame())
    if not pearson.empty:
        pearson.to_csv(out_dir / "corr_pearson_numeric.csv", index=True)
        spearman.to_csv(out_dir / "corr_spearman_numeric.csv", index=True)
        plot_heatmap(pearson, "Pearson (numeric)", out_dir / "heatmap_pearson_numeric.png")
        plot_heatmap(spearman, "Spearman (numeric)", out_dir / "heatmap_spearman_numeric.png")
        log("Saved numeric correlation CSVs and heatmaps.")
    else:
        log("No numeric columns remain after filtering; skipped numeric correlations.")

    if len(cat_cols) >= 2:
        vmat = cramers_v_matrix(df, cat_cols)
        vmat.to_csv(out_dir / "assoc_cramersV_categorical.csv", index=True)
        plot_heatmap(vmat, "CramÃ©r's V (categorical)", out_dir / "heatmap_cramersV_categorical.png")
        log("Saved CramÃ©r's V matrix and heatmap.")
    elif len(cat_cols) == 1:
        log("Only one categorical column; skipped CramÃ©r's V.")

    assoc = mixed_assoc_matrix(df, num_cols, cat_cols)
    assoc.to_csv(out_dir / "association_matrix_all.csv", index=True)
    plot_heatmap(assoc, "Association matrix (mixed types)", out_dir / "heatmap_association_all.png")
    log("Saved unified association matrix and heatmap.")

    if args.target_col and args.target_col in df.columns:
        t = args.target_col
        is_num_t = pd.api.types.is_numeric_dtype(df[t]) and (t in num_cols)
        scores: Dict[str, float] = {}
        for c in df.columns:
            if c == t:
                continue
            s = np.nan
            if is_num_t and c in num_cols:
                s = abs(df[[t, c]].corr(method="spearman").iloc[0, 1])
            elif (not is_num_t) and c in cat_cols:
                s = _cramers_v_bias_corrected(pd.crosstab(df[t].astype("category"), df[c].astype("category")))
            else:
                if is_num_t and c in cat_cols:
                    s = correlation_ratio(df[c], df[t])
                elif (not is_num_t) and c in num_cols:
                    s = correlation_ratio(df[t], df[c])
            scores[c] = s
        imp = pd.Series(scores, name=f"assoc_with_{t}").sort_values(ascending=False)
        imp.to_csv(out_dir / f"importance_vs_{t}.csv", header=True)
        log(f"Saved importance_vs_{t}.csv (top 10): " + ", ".join([f"{k}:{imp[k]:.3f}" for k in imp.index[:10]]))
    else:
        if args.target_col:
            log(f"[WARN] target_col '{args.target_col}' not found; skipping importance table.")

    log(f"All done. Outputs in: {out_dir.resolve()}")

if __name__ == "__main__":
    main()
