#!/usr/bin/env python3
from __future__ import annotations

import argparse
import inspect
import json
import logging
import pickle
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from pgmpy.inference import VariableElimination

from artifact_contracts import PERSON_MODELS_WIDE_CSV, detect_model_metric_columns, require_columns
from path_policy import resolve_existing_path, resolve_output_dir

DEFAULT_CSV = Path("artifacts/csv/person_models_wide.csv")
DEFAULT_OUT_DIR = Path("artifacts/bn")


def log(msg: str) -> None:
    """Print a timestamped log message."""
    from time import strftime

    print(f"[{strftime('%H:%M:%S')}] {msg}")


def print_cols(df: pd.DataFrame, name: str, limit: int = 60) -> None:
    """Log DataFrame shape and a preview of column names."""
    cols = list(map(str, df.columns.tolist()))
    sample = ", ".join(cols[:limit])
    suffix = "" if len(cols) <= limit else f", ... (+{len(cols) - limit} more)"
    log(f"[{name}] shape={df.shape} | columns({len(cols)}): {sample}{suffix}")


def resolve_path(raw_path: str | Path, *, must_exist: bool = False) -> Path:
    """Resolve a path relative to the current working directory."""
    return resolve_existing_path(raw_path, must_exist=must_exist)


def discretize_numeric(
    df: pd.DataFrame,
    bins: int = 4,
    strategy: str = "quantile",
    exclude: List[str] | None = None,
) -> pd.DataFrame:
    """Discretize numeric columns using quantile or uniform binning."""
    if exclude is None:
        exclude = []

    out = df.copy()
    num_cols = out.select_dtypes(include=[np.number]).columns.tolist()
    num_cols = [c for c in num_cols if c not in exclude]

    for c in num_cols:
        try:
            nunq = out[c].nunique(dropna=True)
            if nunq <= 1:
                continue
            if strategy == "quantile":
                out[c] = pd.qcut(out[c], q=min(bins, nunq), duplicates="drop")
            else:
                out[c] = pd.cut(out[c], bins=min(bins, nunq))
        except Exception as e:
            log(f"[WARN] discretize failed for {c}: {e} (leaving as-is)")
    return out


def to_discrete_codes(
    df: pd.DataFrame,
    *,
    keep_missing_as_state: bool = True,
    missing_token: str = "__MISSING__",
) -> pd.DataFrame:
    """Convert columns to categorical integer codes with missing-value handling."""
    disc = pd.DataFrame(index=df.index)
    for c in df.columns:
        s = df[c].astype("object")
        if keep_missing_as_state:
            s = s.where(~pd.isna(s), missing_token)
        disc[c] = pd.Categorical(s).codes

    if keep_missing_as_state:
        return disc.astype("int64")

    mask = ~(disc == -1).any(axis=1)
    dropped = int((~mask).sum())
    if dropped > 0:
        log(f"[WARN] dropping {dropped} rows with missing values after discretization.")
    return disc.loc[mask].astype("int64")


def drop_all_missing_columns(df: pd.DataFrame, *, protected: List[str] | None = None) -> pd.DataFrame:
    """Drop fully missing columns except those protected."""
    protected = protected or []
    all_missing = [c for c in df.columns if c not in protected and df[c].isna().all()]
    if not all_missing:
        return df
    preview = ", ".join(all_missing[:20]) + (" ..." if len(all_missing) > 20 else "")
    log(f"[WARN] Dropping all-missing columns: {preview}")
    return df[[c for c in df.columns if c not in all_missing]]


def draw_network_png(
    nodes: Iterable[str],
    edges: Iterable[Tuple[str, str]],
    out_path: Path,
    edge_labels: Dict[Tuple[str, str], str] | None = None,
) -> None:
    """Render a directed network graph and save it as a PNG."""
    G = nx.DiGraph()
    G.add_nodes_from(nodes)
    G.add_edges_from(edges)

    pos = nx.spring_layout(G, seed=42)

    plt.figure(figsize=(7, 7))
    nx.draw(
        G,
        pos,
        with_labels=True,
        node_color="lightblue",
        node_size=900,
        font_size=10,
        arrows=True,
    )
    if edge_labels:
        shown = {e: edge_labels[e] for e in edge_labels if e in G.edges}
        nx.draw_networkx_edge_labels(G, pos, edge_labels=shown, font_size=9)

    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def json_safe(x):
    """Convert values to JSON-serializable Python objects."""
    import numbers

    if isinstance(x, numbers.Integral):
        return int(x)
    if isinstance(x, numbers.Real):
        return float(x)

    if isinstance(x, (np.integer, np.int_, np.int64)):
        return int(x)
    if isinstance(x, (np.floating, np.float64)):
        return float(x)
    if isinstance(x, (np.ndarray, list, tuple, set)):
        return [json_safe(v) for v in list(x)]

    if hasattr(pd, "Interval") and isinstance(x, pd.Interval):
        closed = getattr(x, "closed", "right")
        left = json_safe(x.left)
        right = json_safe(x.right)
        bracketL = "[" if closed in ("left", "both") else "("
        bracketR = "]" if closed in ("right", "both") else ")"
        return f"{bracketL}{left}, {right}{bracketR}"

    if isinstance(x, dict):
        return {str(k): json_safe(v) for k, v in x.items()}

    return str(x)


def _random_chain_dag(cols: list[str]) -> "BNModel":
    """Build a deterministic chain DAG over the provided column order."""
    try:
        from pgmpy.models import BayesianModel as _BM
    except Exception:
        from pgmpy.models import DiscreteBayesianNetwork as _BM

    order = list(cols)
    edges = [(order[i], order[i + 1]) for i in range(len(order) - 1)]
    m = _BM()
    m.add_nodes_from(order)
    m.add_edges_from(edges)
    return m


def _estimate_with_restarts(
    hc,
    scorer,
    cols: list[str],
    estimate_kwargs: dict,
    n_restarts: int,
):
    """Run hill-climb estimation from multiple starts and keep the best model."""
    sig = inspect.signature(hc.estimate)
    allowed = set(sig.parameters.keys())

    def filtered_kwargs(extra: Dict | None = None) -> Dict:
        """Keep only estimate arguments supported by the installed pgmpy version."""
        base = {k: v for k, v in estimate_kwargs.items() if k in allowed}
        if extra:
            for k, v in extra.items():
                if k in allowed:
                    base[k] = v
        return base

    def safe_score(model, *, label: str) -> float:
        """Score a model and return negative infinity on failure."""
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                s = float(scorer.score(model))
        except Exception as e:
            log(f"[WARN] scorer failed for {label}: {e}")
            return -np.inf
        if not np.isfinite(s):
            log(f"[WARN] non-finite score for {label}; treating as -inf")
            return -np.inf
        return s

    def safe_estimate(kw: Dict, *, label: str):
        """Estimate a structure and return None when estimation fails."""
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                return hc.estimate(**kw)
        except Exception as e:
            log(f"[WARN] structure estimate failed for {label}: {e}")
            return None

    best_model = None
    best_score = -np.inf

    kw0 = filtered_kwargs()
    model0 = safe_estimate(kw0, label="default start")
    if model0 is not None:
        s0 = safe_score(model0, label="default start")
        best_model, best_score = model0, s0
    else:
        best_model = _random_chain_dag(cols)
        best_score = -np.inf

    for i in range(n_restarts):
        start = _random_chain_dag(cols)
        kw = filtered_kwargs({"start_dag": start})
        m = safe_estimate(kw, label=f"restart {i + 1}")
        if m is None:
            continue
        s = safe_score(m, label=f"restart {i + 1}")
        if s > best_score:
            best_model, best_score = m, s

    return best_model, best_score


def edge_labels_from_score_gain(scorer, learned_model) -> Dict[tuple, str]:
    """Compute per-edge local score gain labels for a learned graph."""
    labels: Dict[tuple, str] = {}
    try:
        nodes = list(learned_model.nodes())
        preds_of = {v: set(learned_model.predecessors(v)) for v in nodes}
    except Exception:
        edges = list(getattr(learned_model, "edges", lambda: [])())
        preds_of: Dict[str, set] = {}
        for u, v in edges:
            preds_of.setdefault(v, set()).add(u)

    for v, preds in preds_of.items():
        if not preds:
            continue
        with_v = scorer.local_score(v, list(preds))
        for u in list(preds):
            without_v = scorer.local_score(v, list(preds - {u}))
            delta = with_v - without_v
            labels[(u, v)] = f"{delta:.2f}"
    return labels


def run_posterior_for_scenarios(
    bn,
    target_col: str,
    scenarios: Dict[str, Dict[str, object]],
) -> pd.DataFrame:
    """Return posterior target probabilities for named evidence scenarios."""
    infer = VariableElimination(bn)
    cpds = {cpd.variable: cpd for cpd in bn.get_cpds()}
    state_names = cpds[target_col].state_names[target_col]

    rows: List[Dict[str, object]] = []

    for scenario_name, evidence in scenarios.items():
        filtered_evidence = {k: v for k, v in evidence.items() if k in bn.nodes}
        query = infer.query(
            variables=[target_col],
            evidence=filtered_evidence,
        )
        dist = query[target_col].values

        for idx, state in enumerate(state_names):
            rows.append(
                {
                    "scenario": scenario_name,
                    "target_state": state,
                    "probability": float(dist[idx]),
                }
            )

    df = pd.DataFrame(rows)
    return df


def main() -> None:
    """Parse CLI arguments, learn the Bayesian network, and write artifacts."""
    p = argparse.ArgumentParser(
        description="Learn a Bayesian network (discrete) from a CSV."
    )
    p.add_argument("--csv", default=f"artifacts/csv/{PERSON_MODELS_WIDE_CSV}", help="Input CSV path.")
    p.add_argument(
        "--model_file",
        default="bn_model.pkl",
        help="Filename for pickled Bayesian network model (relative to out_dir).",
    )

    p.add_argument(
        "--out_dir",
        default=str(DEFAULT_OUT_DIR),
        help="Where to write outputs.",
    )
    p.add_argument(
        "--drop_cols",
        default="person_id",
        help="Comma-separated columns to drop (e.g., IDs).",
    )
    p.add_argument(
        "--target_col",
        default="target",
        help="Optional: keep target as-is (categorical) and avoid discretizing it.",
    )
    p.add_argument("--bins", type=int, default=3, help="Quantile bins for numeric discretization.")
    p.add_argument(
        "--strategy",
        choices=["quantile", "uniform"],
        default="quantile",
        help="Discretization strategy.",
    )
    p.add_argument(
        "--max_indegree",
        type=int,
        default=2,
        help="Max parents per node (soft constraint).",
    )
    p.add_argument(
        "--max_iter",
        type=int,
        default=20000,
        help="Max iterations for HillClimbSearch (if supported).",
    )
    p.add_argument(
        "--drop_constant",
        action="store_true",
        help="Drop columns that have a single state.",
    )
    p.add_argument(
        "--score",
        choices=["k2", "bdeu", "bic"],
        default="bdeu",
        help="Structure score: K2, BDeu, or BIC.",
    )
    p.add_argument(
        "--bdeu_ess",
        type=float,
        default=10.0,
        help="Equivalent sample size for BDeu score.",
    )
    p.add_argument(
        "--restarts",
        type=int,
        default=10,
        help="Number of restarts for hill-climbing; best-scoring structure is kept.",
    )
    p.add_argument(
        "--model_nodes",
        default="m1_confidence,m2_confidence,m3_confidence,m4_confidence",
        help=(
            "Comma-separated names of the model columns to highlight with the target. "
            "Default is the main confidence columns for m1–m4."
        ),
    )
    p.add_argument(
        "--clinical_nodes",
        default="mmse_total,cdr_global",
        help="Comma-separated clinical variables (e.g., MMSE, CDR) to highlight in the BN figure.",
    )
    p.add_argument(
        "--star_to_target",
        action="store_true",
        default=False,
        help="If set, draw edges only from each model/clinical node to the target (visual only).",
    )
    p.add_argument(
        "--print_neighbors",
        action="store_true",
        help="If set, print parents/children/Markov blanket for target and model_nodes.",
    )
    p.add_argument(
        "--trust_cases_json",
        default="",
        help="Optional JSON file mapping scenario names to evidence dicts for trust-case inference.",
    )
    p.add_argument(
        "--missing_policy",
        choices=["as_state", "drop_rows"],
        default="as_state",
        help="How to handle missing values before BN fitting.",
    )
    p.add_argument(
        "--missing_token",
        default="__MISSING__",
        help="Category token used when --missing_policy=as_state.",
    )

    args = p.parse_args()

    log(f"[cwd] {Path.cwd()}")

    logging.getLogger("pgmpy").setLevel(logging.WARNING)

    try:
        from pgmpy.estimators import HillClimbSearch
        try:
            from pgmpy.models import BayesianModel as BNModel
        except Exception:
            try:
                from pgmpy.models import DiscreteBayesianNetwork as BNModel
            except Exception:
                from pgmpy.models import BayesianModel as BNModel
        from pgmpy.estimators import MaximumLikelihoodEstimator
    except Exception as e:
        raise SystemExit("This script needs pgmpy. Install with: pip install pgmpy\n" + str(e))

    csv_path = resolve_path(args.csv, must_exist=True)
    out_dir = resolve_output_dir(args.out_dir, default_rel="artifacts/bn")

    df = pd.read_csv(csv_path)
    require_columns(df, ["person_id", "target"], label=PERSON_MODELS_WIDE_CSV)
    metrics_cols = detect_model_metric_columns(df)
    if not metrics_cols:
        log("[WARN] No model metric columns matching mN_{confidence,correct,p_true,margin,sc} were found.")
    log(f"Loaded {csv_path} rows={len(df)} cols={df.shape[1]}")
    print_cols(df, csv_path.name)

    drops = [c.strip() for c in args.drop_cols.split(",") if c.strip()]
    if drops:
        missing = [c for c in drops if c not in df.columns]
        if missing:
            log(f"[WARN] drop_cols not found: {missing}")
        keep = [c for c in df.columns if c not in drops]
        if len(keep) != len(df.columns):
            log(f"Dropping columns: {', '.join([c for c in drops if c in df.columns])}")
            df = df[keep]

    df = drop_all_missing_columns(df, protected=[args.target_col])

    if args.target_col not in df.columns:
        raise SystemExit(
            f"Target column '{args.target_col}' is missing after preprocessing. "
            f"Available columns: {list(df.columns)[:20]}"
        )

    if df[args.target_col].isna().all():
        raise SystemExit(
            f"Target column '{args.target_col}' is entirely missing; cannot learn Bayesian network."
        )

    const_cols = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    if const_cols:
        log(f"[WARN] Columns with a single state: {', '.join(const_cols)}")
        if args.drop_constant:
            df = df[[c for c in df.columns if c not in const_cols]]
            log(f"Dropped constants: {', '.join(const_cols)}")

    exclude = [args.target_col] if args.target_col and args.target_col in df.columns else []
    if exclude:
        log(f"Excluding from numeric discretization: {exclude}")
    df_disc = discretize_numeric(df, bins=args.bins, strategy=args.strategy, exclude=exclude)

    for c in df_disc.columns:
        if df_disc[c].dtype.kind in "iufc":
            nunq = df_disc[c].nunique(dropna=True)
            if nunq > 1:
                try:
                    df_disc[c] = pd.qcut(df_disc[c], q=min(args.bins, nunq), duplicates="drop")
                except Exception:
                    df_disc[c] = pd.Categorical(df_disc[c])

    states = {c: int(pd.Categorical(df_disc[c]).categories.size) for c in df_disc.columns}
    head_states = ", ".join(
        [f"{k}:{v}" for k, v in list(states.items())[:20]]
    ) + (" ..." if len(states) > 20 else "")
    log("State counts after discretization: " + head_states)

    keep_missing_as_state = args.missing_policy == "as_state"
    disc_codes = to_discrete_codes(
        df_disc,
        keep_missing_as_state=keep_missing_as_state,
        missing_token=args.missing_token,
    )
    disc_codes_full = disc_codes.copy()

    coded_const_cols = [
        c
        for c in disc_codes_full.columns
        if c != args.target_col and disc_codes_full[c].nunique(dropna=True) <= 1
    ]
    if coded_const_cols:
        preview = ", ".join(coded_const_cols[:20]) + (" ..." if len(coded_const_cols) > 20 else "")
        log(f"[WARN] Dropping single-state coded columns: {preview}")
        disc_codes_full = disc_codes_full[[c for c in disc_codes_full.columns if c not in coded_const_cols]]

    model_nodes: List[str] = []
    clinical_nodes: List[str] = []
    draw_core: List[str] = []

    if args.model_nodes:
        model_nodes = [c.strip() for c in args.model_nodes.split(",") if c.strip()]

    if args.clinical_nodes:
        clinical_nodes = [c.strip() for c in args.clinical_nodes.split(",") if c.strip()]

    present_model = [c for c in model_nodes if c in disc_codes_full.columns]
    missing_model = sorted(set(model_nodes) - set(present_model))

    present_clin = [c for c in clinical_nodes if c in disc_codes_full.columns]
    missing_clin = sorted(set(clinical_nodes) - set(present_clin))

    if missing_model:
        log(f"[WARN] model_nodes not found and will be ignored: {missing_model}")
    if missing_clin:
        log(f"[WARN] clinical_nodes not found and will be ignored: {missing_clin}")

    if args.target_col and args.target_col in disc_codes_full.columns:
        draw_core.append(args.target_col)
    draw_core.extend(present_model)
    draw_core.extend(present_clin)

    draw_core = [c for c in draw_core if c in disc_codes_full.columns]
    draw_core = list(dict.fromkeys(draw_core))

    disc_codes = disc_codes_full
    log(f"Discrete data shape after missing handling ({args.missing_policy}): {disc_codes.shape}")
    if disc_codes.shape[0] == 0:
        raise SystemExit(
            "No rows available for BN after preprocessing. "
            "Use --missing_policy as_state (default), reduce sparse columns, or verify upstream CSV generation."
        )
    if disc_codes.shape[0] < 5:
        log("[WARN] Very few rows after cleaning; learned structure may be unstable.")

    if args.target_col not in disc_codes.columns:
        raise SystemExit(
            f"Target column '{args.target_col}' was dropped during preprocessing; cannot continue."
        )

    log(f"Learning structure with HillClimb + {args.score.upper()} score …")

    try:
        from pgmpy.estimators import K2Score as _K2Score
    except Exception:
        from pgmpy.estimators import K2 as _K2Score

    _BDeuScore = None
    if args.score == "bdeu":
        try:
            from pgmpy.estimators import BDeu as _BDeuScore
        except Exception:
            _BDeuScore = None

    _BicScore = None
    if args.score == "bic":
        try:
            from pgmpy.estimators import BIC as _BicScore
        except Exception:
            try:
                from pgmpy.estimators import BICScore as _BicScore
            except Exception:
                _BicScore = None

    if args.score == "k2":
        scorer = _K2Score(disc_codes)
    elif args.score == "bdeu":
        if _BDeuScore is None:
            raise SystemExit("BDeuScore isn’t available in your pgmpy version. Use --score k2 or upgrade pgmpy.")
        scorer = _BDeuScore(disc_codes, equivalent_sample_size=args.bdeu_ess)
    elif args.score == "bic":
        if _BicScore is None:
            raise SystemExit("BIC score isn’t available in your pgmpy version. Use --score k2/bdeu or upgrade pgmpy.")
        scorer = _BicScore(disc_codes)
    else:
        scorer = _K2Score(disc_codes)

    from pgmpy.estimators import HillClimbSearch

    hc = HillClimbSearch(disc_codes)
    estimate_kwargs: Dict = {"scoring_method": scorer}
    for k, v in (
        ("max_indegree", args.max_indegree),
        ("max_iter", args.max_iter),
        ("show_progress", False),
    ):
        estimate_kwargs[k] = v

    cols_sorted = list(disc_codes.columns)
    learned, best_score = _estimate_with_restarts(
        hc, scorer, cols_sorted, estimate_kwargs, args.restarts
    )

    if not np.isfinite(best_score):
        if args.score != "k2":
            log("[WARN] Non-finite structure score with selected scorer; retrying with K2.")
            scorer = _K2Score(disc_codes)
            estimate_kwargs["scoring_method"] = scorer
            learned, best_score = _estimate_with_restarts(
                hc, scorer, cols_sorted, estimate_kwargs, args.restarts
            )
        if not np.isfinite(best_score):
            raise SystemExit(
                "Structure learning failed to produce a finite score. "
                "Check data coverage and missingness in person_models_wide.csv."
            )

    log(f"Best restart score = {best_score:.4f}")

    try:
        edges = list(learned.edges())
    except Exception:
        try:
            edges = list(getattr(learned, "model").edges())
        except Exception:
            raise SystemExit("Could not read edges from learned structure. Check pgmpy version.")

    log(
        "Learned edges ({len_e}): {edges_str}".format(
            len_e=len(edges),
            edges_str=", ".join([f"{u}->{v}" for u, v in edges]) if edges else "(none)",
        )
    )

    existing_edges = set(edges)
    forced_edges: List[Tuple[str, str]] = []

    if args.target_col and args.target_col in disc_codes.columns:
        for node in present_model:
            if node in disc_codes.columns and (node, args.target_col) not in existing_edges:
                forced_edges.append((node, args.target_col))

    if forced_edges:
        g = nx.DiGraph()
        g.add_nodes_from(list(disc_codes.columns))
        g.add_edges_from(edges)

        added: List[Tuple[str, str]] = []
        skipped_cycle: List[Tuple[str, str]] = []
        for u, v in forced_edges:
            if u == v or nx.has_path(g, v, u):
                skipped_cycle.append((u, v))
                continue
            g.add_edge(u, v)
            edges.append((u, v))
            added.append((u, v))

        if added:
            log(
                "Forced additional model→target edges after search: "
                + ", ".join(f"{u}->{v}" for u, v in added)
            )
        if skipped_cycle:
            log(
                "[WARN] Skipped forced model→target edges that would create cycles: "
                + ", ".join(f"{u}->{v}" for u, v in skipped_cycle)
            )

    log("Fitting CPDs (MLE) …")
    bn = BNModel()
    bn.add_nodes_from(list(disc_codes.columns))
    bn.add_edges_from(edges)

    try:
        from pgmpy.estimators import MaximumLikelihoodEstimator
        bn.fit(disc_codes, estimator=MaximumLikelihoodEstimator)
    except Exception as e:
        raise SystemExit(f"Fitting failed: {e}")

    try:
        bn.check_model()
    except Exception as e:
        log(f"[WARN] post-fit check_model raised: {e}")

    out_dir = resolve_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model_path = out_dir / args.model_file
    with open(model_path, "wb") as f:
        pickle.dump(bn, f)
    log(f"Saved Bayesian network model to: {model_path.resolve()}")

    edges_csv = out_dir / "bn_edges.csv"
    pd.DataFrame(edges, columns=["u", "v"]).to_csv(edges_csv, index=False)

    nodes = list(disc_codes.columns)
    adj = pd.DataFrame(0, index=nodes, columns=nodes, dtype=int)
    for u, v in edges:
        adj.loc[u, v] = 1
    adj_csv = out_dir / "bn_adjacency.csv"
    adj.to_csv(adj_csv, index=True)

    cpd_dict: Dict[str, dict] = {}
    try:
        for cpd in bn.get_cpds():
            vals = json_safe(np.asarray(cpd.values).tolist())
            evid = list(cpd.variables[1:]) if len(cpd.variables) > 1 else []
            sn: Dict[str, List[object]] = {}
            if getattr(cpd, "state_names", None):
                for k, v in cpd.state_names.items():
                    sn[str(k)] = [json_safe(s) for s in v]
            cpd_dict[str(cpd.variable)] = {
                "cardinality": json_safe(cpd.variable_card),
                "values": vals,
                "evidence": [str(e) for e in evid],
                "state_names": sn,
            }
    except Exception as e:
        log(f"[WARN] collecting CPDs failed: {e}")
    with open(out_dir / "bn_cpds.json", "w") as f:
        json.dump(json_safe(cpd_dict), f, indent=2)

    from math import isnan

    if args.target_col and args.target_col in disc_codes.columns:
        try:
            all_edge_labels = edge_labels_from_score_gain(scorer, learned)
        except Exception:
            all_edge_labels = {}

        gain_rows: List[Dict[str, object]] = []
        for (u, v), lab in all_edge_labels.items():
            if v != args.target_col:
                continue
            try:
                gain_val = float(lab)
            except Exception:
                continue
            if isnan(gain_val):
                continue
            gain_rows.append({"parent": u, "child": v, "score_gain": gain_val})

        if gain_rows:
            df_gain = (
                pd.DataFrame(gain_rows)
                .sort_values("score_gain", ascending=False)
                .reset_index(drop=True)
            )
            gain_csv = out_dir / "bn_importance_score_gain.csv"
            df_gain.to_csv(gain_csv, index=False)
            log(f"Wrote score-gain importance to: {gain_csv.resolve()}")

        from sklearn.metrics import mutual_info_score

        mi_rows: List[Dict[str, object]] = []
        candidate_nodes = [n for n in present_model + present_clin if n in disc_codes.columns]
        for n in candidate_nodes:
            mi = mutual_info_score(disc_codes[args.target_col], disc_codes[n])
            mi_rows.append({"node": n, "mutual_information": float(mi)})

        if mi_rows:
            df_mi = (
                pd.DataFrame(mi_rows)
                .sort_values("mutual_information", ascending=False)
                .reset_index(drop=True)
            )
            mi_csv = out_dir / "bn_importance_mutual_info.csv"
            df_mi.to_csv(mi_csv, index=False)
            log(f"Wrote mutual-information importance to: {mi_csv.resolve()}")

    if args.trust_cases_json and args.target_col in bn.nodes:
        trust_path = resolve_path(args.trust_cases_json, must_exist=True)
        with open(trust_path, "r") as f:
            scenarios = json.load(f)

        log(f"Running trust-case inference for {len(scenarios)} scenarios.")
        post_df = run_posterior_for_scenarios(
            bn=bn,
            target_col=args.target_col,
            scenarios=scenarios,
        )

        post_csv = out_dir / "bn_trust_cases_posteriors.csv"
        post_df.to_csv(post_csv, index=False)
        log(f"Wrote trust-case posteriors to: {post_csv.resolve()}")

        for scenario_name, group in post_df.groupby("scenario"):
            plt.figure(figsize=(4, 3))
            ordered = group.sort_values("target_state")
            plt.bar(
                ordered["target_state"],
                ordered["probability"],
            )
            plt.ylabel("P(target_state | evidence)")
            plt.title(f"Posterior for {scenario_name}")
            plt.tight_layout()
            out_png = out_dir / f"bn_trust_{scenario_name}.png"
            plt.savefig(out_png)
            plt.close()
            log(f"Wrote trust-case plot: {out_png.resolve()}")

    all_nodes = list(disc_codes_full.columns)
    edges_set = list(edges)

    if draw_core:
        draw_nodes = set(draw_core)
    else:
        draw_nodes = set(all_nodes)

    if args.star_to_target and args.target_col and args.target_col in draw_nodes:
        target = args.target_col
        draw_edges = [
            (n, target) for n in draw_nodes if n != target and (n, target) in edges_set
        ]
    else:
        draw_edges = [
            (u, v) for (u, v) in edges_set if u in draw_nodes and v in draw_nodes
        ]

    learned_set = set(edges)
    draw_set = set(draw_edges)

    if draw_set:
        log("Verifying edges drawn in the subgraph actually exist in the learned structure:")
        missing_in_learned = sorted(
            [f"{u}->{v}" for (u, v) in draw_set if (u, v) not in learned_set]
        )
        if missing_in_learned:
            log("  MISMATCH: drawn but not in learned -> " + ", ".join(missing_in_learned))
        else:
            log("  OK: all drawn edges are in the learned structure.")

    if args.print_neighbors:
        try:
            def _safe(lst: List[str]) -> str:
                """Format a list of node names for log output."""
                return ", ".join(map(str, lst)) if lst else "(none)"

            keys: List[str] = []
            if args.target_col and args.target_col in all_nodes:
                keys.append(args.target_col)
            if args.model_nodes:
                for nm in [c.strip() for c in args.model_nodes.split(",") if c.strip()]:
                    if nm in all_nodes:
                        keys.append(nm)
            keys = sorted(set(keys))

            if keys:
                log("Neighbor summary (parents/children/Markov blanket):")
                for node in keys:
                    try:
                        parents = sorted(list(bn.get_parents(node)))
                        children = sorted(list(bn.get_children(node)))
                        blanket = sorted(list(bn.get_markov_blanket(node)))
                        log(
                            f"  [{node}] parents={_safe(parents)} | "
                            f"children={_safe(children)} | blanket={_safe(blanket)}"
                        )
                    except Exception as e:
                        log(f"  [{node}] neighbor summary failed: {e}")
            else:
                log("No nodes selected for neighbor summary.")
        except Exception as e:
            log(f"[WARN] neighbor summary failed: {e}")

    png = out_dir / "bn_graph.png"
    try:
        draw_network_png(sorted(draw_nodes), draw_edges, png, edge_labels=None)
        log(f"Wrote graph: {png.resolve()}")
    except Exception as e:
        log(f"[WARN] failed to render graph: {e}")


if __name__ == "__main__":
    main()
