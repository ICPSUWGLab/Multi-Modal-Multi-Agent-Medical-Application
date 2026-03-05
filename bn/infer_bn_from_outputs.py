#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from pgmpy.inference import VariableElimination

from shared.artifact_contracts import PERSON_MODELS_WIDE_CSV, require_columns
from shared.path_policy import resolve_existing_path, resolve_output_dir


def log(msg: str) -> None:
    from time import strftime

    print(f"[{strftime('%H:%M:%S')}] {msg}")


def json_safe(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [json_safe(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        xf = float(x)
        return xf if np.isfinite(xf) else None
    return x


def _safe_name(text: str) -> str:
    t = (text or "").strip()
    if not t:
        t = "person"
    return "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in t)


def _normalize_person_id_text(raw: Any, *, fallback: str) -> str:
    """Normalize person_id text so integer-like numeric IDs avoid trailing '.0'."""
    if raw is None:
        return fallback

    num = pd.to_numeric(pd.Series([raw]), errors="coerce").iloc[0]
    if np.isfinite(num):
        xf = float(num)
        if xf.is_integer():
            return str(int(xf))
        return str(xf)

    text = str(raw).strip()
    return text if text else fallback


def _bn_nodes_edges(bn) -> Tuple[List[str], List[Tuple[str, str]]]:
    try:
        nodes = list(map(str, bn.nodes()))
    except Exception:
        nodes = list(map(str, getattr(bn, "nodes", lambda: [])()))

    try:
        edges = [(str(u), str(v)) for u, v in bn.edges()]
    except Exception:
        try:
            edges = [(str(u), str(v)) for u, v in getattr(bn, "model").edges()]
        except Exception:
            edges = []
    return nodes, edges


def _state_count_for_node(bn, node: str) -> Optional[int]:
    try:
        for cpd in bn.get_cpds():
            if str(cpd.variable) == node:
                card = int(getattr(cpd, "variable_card", 0))
                if card > 0:
                    return card
                sn = getattr(cpd, "state_names", None) or {}
                if node in sn and len(sn[node]) > 0:
                    return int(len(sn[node]))
                vals = np.asarray(getattr(cpd, "values", []))
                if vals.ndim >= 1 and vals.shape[0] > 0:
                    return int(vals.shape[0])
    except Exception:
        return None
    return None


def _target_state_names(bn, target_col: str) -> List[str]:
    try:
        for cpd in bn.get_cpds():
            if str(cpd.variable) != str(target_col):
                continue
            sn = getattr(cpd, "state_names", None) or {}
            if target_col in sn:
                return [str(s) for s in sn[target_col]]

            card = int(getattr(cpd, "variable_card", 0))
            if card > 0:
                return [str(i) for i in range(card)]

            vals = np.asarray(getattr(cpd, "values", []))
            if vals.ndim >= 1 and vals.shape[0] > 0:
                return [str(i) for i in range(int(vals.shape[0]))]
    except Exception:
        pass

    try:
        infer = VariableElimination(bn)
        q = infer.query(variables=[target_col])
        vals = _extract_query_values(q, target_col)
        return [str(i) for i in range(int(vals.shape[0]))]
    except Exception:
        return ["0", "1"]


def _extract_query_values(query_obj: Any, target_col: str) -> np.ndarray:
    """Extract posterior values from pgmpy query output across versions.

    Some pgmpy versions return a DiscreteFactor directly for single-variable
    queries, while others return a dict-like result keyed by variable.
    """
    factor: Any = None

    # Newer/alternate behavior: direct DiscreteFactor return.
    if hasattr(query_obj, "values") and not isinstance(query_obj, dict):
        factor = query_obj

    # Legacy behavior: dict-like query result, e.g. result[target_col].
    if factor is None:
        try:
            factor = query_obj[target_col]
        except Exception:
            factor = None

    # Last resort for unusual mapping shapes.
    if factor is None and isinstance(query_obj, dict) and query_obj:
        try:
            factor = next(iter(query_obj.values()))
        except Exception:
            factor = None

    if factor is None:
        raise TypeError(f"Unsupported query output type: {type(query_obj)}")

    values = np.asarray(getattr(factor, "values", factor), dtype=float).reshape(-1)
    if values.size == 0:
        raise ValueError("Posterior distribution is empty.")
    return values


def _detect_evidence_cols(df: pd.DataFrame, suffix: str) -> List[str]:
    pat = re.compile(rf"^m\d+_{re.escape(suffix)}$")
    return sorted([str(c) for c in df.columns if pat.match(str(c))])


def _build_quantile_edges(series: pd.Series, bins: int) -> Optional[np.ndarray]:
    s = pd.to_numeric(series, errors="coerce").astype(float)
    s = s[np.isfinite(s)]
    if s.shape[0] < 2:
        return None

    nunq = int(pd.Series(s).nunique(dropna=True))
    if nunq < 2:
        return None

    q = int(max(2, min(bins, nunq)))
    try:
        _, edges = pd.qcut(s, q=q, retbins=True, duplicates="drop")
        edges = np.asarray(edges, dtype=float)
    except Exception:
        lo = float(np.nanmin(s))
        hi = float(np.nanmax(s))
        if not (np.isfinite(lo) and np.isfinite(hi)):
            return None
        if hi <= lo:
            hi = lo + 1e-6
        edges = np.linspace(lo, hi, q + 1)

    edges = np.unique(edges)
    if edges.size < 2:
        return None
    return edges


def _align_edges_to_state_count(edges: np.ndarray, state_count: int, values: pd.Series) -> np.ndarray:
    if state_count <= 0:
        return edges
    if edges.size == state_count + 1:
        return edges

    vals = pd.to_numeric(values, errors="coerce").astype(float)
    vals = vals[np.isfinite(vals)]
    if vals.shape[0] < 2:
        lo = float(edges[0])
        hi = float(edges[-1])
        if hi <= lo:
            hi = lo + 1e-6
        return np.linspace(lo, hi, state_count + 1)

    qs = np.linspace(0.0, 1.0, state_count + 1)
    out = np.asarray(np.quantile(vals, qs), dtype=float)
    out = np.unique(out)
    if out.size < 2:
        lo = float(np.nanmin(vals))
        hi = float(np.nanmax(vals))
        if hi <= lo:
            hi = lo + 1e-6
        out = np.linspace(lo, hi, state_count + 1)

    if out.size != state_count + 1:
        lo = float(out[0])
        hi = float(out[-1])
        if hi <= lo:
            hi = lo + 1e-6
        out = np.linspace(lo, hi, state_count + 1)
    return out


def _encode_numeric(value: Any, edges: np.ndarray, state_count: int) -> Optional[int]:
    xv = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if not np.isfinite(xv):
        return None
    idx = int(np.searchsorted(edges, float(xv), side="right") - 1)
    idx = max(0, min(state_count - 1, idx))
    return idx


def _build_discretizer_for_col(
    *,
    bn,
    col: str,
    reference_df: pd.DataFrame,
    fallback_df: pd.DataFrame,
    bins: int,
) -> Dict[str, Any]:
    state_count = _state_count_for_node(bn, col)
    if state_count is None or state_count <= 0:
        state_count = bins

    src = reference_df[col] if col in reference_df.columns else fallback_df[col]
    edges = _build_quantile_edges(src, bins=max(2, bins))
    if edges is not None:
        edges = _align_edges_to_state_count(edges, int(state_count), src)
        return {
            "kind": "numeric",
            "state_count": int(state_count),
            "edges": edges.astype(float).tolist(),
        }

    cat = pd.Categorical(src.astype("string").fillna("__MISSING__"))
    mapping = {str(v): int(i) for i, v in enumerate(cat.categories)}
    if not mapping:
        mapping = {"__MISSING__": 0}
    max_state = max(0, int(state_count) - 1)
    mapping = {k: min(max_state, int(v)) for k, v in mapping.items()}
    return {
        "kind": "categorical",
        "state_count": int(state_count),
        "mapping": mapping,
        "default_state": 0,
    }


def _encode_evidence_value(raw: Any, spec: Dict[str, Any]) -> Optional[int]:
    if spec["kind"] == "numeric":
        edges = np.asarray(spec["edges"], dtype=float)
        return _encode_numeric(raw, edges, int(spec["state_count"]))

    if pd.isna(raw):
        return None
    key = str(raw)
    out = int(spec["mapping"].get(key, int(spec.get("default_state", 0))))
    return max(0, min(int(spec["state_count"]) - 1, out))


def _draw_structure_graph(nodes: List[str], edges: List[Tuple[str, str]], out_png: Path) -> None:
    G = nx.DiGraph()
    G.add_nodes_from(nodes)
    G.add_edges_from(edges)
    pos = nx.spring_layout(G, seed=42)

    plt.figure(figsize=(10, 8))
    nx.draw_networkx_nodes(G, pos, node_size=1100, node_color="#CFE8FF", edgecolors="#4A4A4A")
    nx.draw_networkx_edges(G, pos, arrows=True, arrowstyle="-|>", width=1.6, alpha=0.8)
    nx.draw_networkx_labels(G, pos, font_size=9)
    plt.axis("off")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_png, dpi=210, bbox_inches="tight")
    plt.close()


def _draw_overlay_graph(
    *,
    nodes: List[str],
    edges: List[Tuple[str, str]],
    target_col: str,
    person_id: str,
    evidence_states: Dict[str, int],
    posterior: Dict[str, float],
    out_png: Path,
) -> None:
    G = nx.DiGraph()
    G.add_nodes_from(nodes)
    G.add_edges_from(edges)
    pos = nx.spring_layout(G, seed=42)

    default_nodes = [n for n in nodes if n not in evidence_states and n != target_col]
    evidence_nodes = [n for n in nodes if n in evidence_states and n != target_col]
    target_nodes = [n for n in nodes if n == target_col]

    plt.figure(figsize=(11, 8.5))
    if default_nodes:
        nx.draw_networkx_nodes(
            G,
            pos,
            nodelist=default_nodes,
            node_size=1000,
            node_color="#E5EEF7",
            edgecolors="#666",
        )
    if evidence_nodes:
        nx.draw_networkx_nodes(
            G,
            pos,
            nodelist=evidence_nodes,
            node_size=1150,
            node_color="#FFDDAA",
            edgecolors="#A05A00",
            linewidths=1.5,
        )
    if target_nodes:
        nx.draw_networkx_nodes(
            G,
            pos,
            nodelist=target_nodes,
            node_size=1300,
            node_color="#CFF4D2",
            edgecolors="#2E7D32",
            linewidths=1.7,
        )

    nx.draw_networkx_edges(G, pos, arrows=True, arrowstyle="-|>", width=1.6, alpha=0.8)
    nx.draw_networkx_labels(G, pos, font_size=9)

    evidence_lines = [f"{k}={v}" for k, v in sorted(evidence_states.items())]
    post_sorted = sorted(posterior.items(), key=lambda kv: kv[1], reverse=True)
    posterior_lines = [f"{k}: {v:.4f}" for k, v in post_sorted]
    text = [f"person_id={person_id}", "", "Evidence states:"]
    text.extend(evidence_lines if evidence_lines else ["(none)"])
    text.extend(["", f"Posterior {target_col}:"])
    text.extend(posterior_lines if posterior_lines else ["(unavailable)"])

    plt.gcf().text(
        0.02,
        0.02,
        "\n".join(text),
        fontsize=9,
        ha="left",
        va="bottom",
        bbox={"facecolor": "white", "alpha": 0.92, "edgecolor": "#999", "boxstyle": "round,pad=0.35"},
    )

    plt.axis("off")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_png, dpi=210, bbox_inches="tight")
    plt.close()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Run pretrained BN posterior inference from request-time model outputs and render inference graphs."
        )
    )
    p.add_argument("--csv", default=f"artifacts/csv/{PERSON_MODELS_WIDE_CSV}", help="Input person_models_wide.csv path.")
    p.add_argument("--bn_model", default="artifacts/bn/bn_model.pkl", help="Pretrained BN model pickle path.")
    p.add_argument(
        "--reference_csv",
        default=f"artifacts/csv/{PERSON_MODELS_WIDE_CSV}",
        help="Reference CSV used to derive evidence discretization bins/states.",
    )
    p.add_argument("--out_dir", default="artifacts/bn_inference", help="Output directory for BN inference artifacts.")
    p.add_argument("--target_col", default="target", help="Target node in the pretrained BN.")
    p.add_argument(
        "--evidence_suffix",
        default="confidence",
        help="Use evidence columns matching mN_<evidence_suffix> (default: mN_confidence).",
    )
    p.add_argument("--bins", type=int, default=3, help="Default discretization bins before alignment to BN state count.")
    p.add_argument("--person_id", default="", help="Optional person_id filter.")
    p.add_argument(
        "--max_overlay_graphs",
        type=int,
        default=20,
        help="Maximum number of overlay graphs to write (set <=0 for no limit).",
    )
    p.add_argument("--no_graphs", action="store_true", help="Skip graph rendering.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    csv_path = resolve_existing_path(args.csv, must_exist=True)
    bn_path = resolve_existing_path(args.bn_model, must_exist=True)
    ref_path = resolve_existing_path(args.reference_csv, must_exist=True)
    out_dir = resolve_output_dir(args.out_dir, default_rel="artifacts/bn_inference")

    with open(bn_path, "rb") as f:
        bn = pickle.load(f)

    nodes, edges = _bn_nodes_edges(bn)
    if not nodes:
        raise SystemExit(f"Loaded BN from {bn_path} has no nodes.")
    if args.target_col not in nodes:
        raise SystemExit(
            f"Target node '{args.target_col}' is not present in the BN nodes. Available sample: {nodes[:20]}"
        )

    df = pd.read_csv(csv_path)
    require_columns(df, ["person_id"], label=PERSON_MODELS_WIDE_CSV)
    if args.person_id.strip():
        df = df[df["person_id"].astype(str) == args.person_id.strip()].copy()
    if df.empty:
        raise SystemExit("No rows available for BN inference after person_id filtering.")

    ref_df = pd.read_csv(ref_path)

    evidence_cols_raw = _detect_evidence_cols(df, args.evidence_suffix)
    if not evidence_cols_raw:
        raise SystemExit(
            f"No evidence columns matching mN_{args.evidence_suffix} found in input CSV: {csv_path}"
        )

    evidence_cols = [c for c in evidence_cols_raw if c in nodes]
    skipped = sorted(set(evidence_cols_raw) - set(evidence_cols))
    if skipped:
        log(f"[WARN] Ignoring evidence columns not present in BN nodes: {skipped}")
    if not evidence_cols:
        raise SystemExit(
            "No usable evidence columns remain after intersecting with BN nodes. "
            f"BN nodes sample: {nodes[:20]}"
        )

    log(f"Input CSV={csv_path}")
    log(f"Reference CSV={ref_path}")
    log(f"BN model={bn_path}")
    log(f"Rows to infer={len(df)}")
    log(f"Evidence columns used ({len(evidence_cols)}): {evidence_cols}")

    discretizers: Dict[str, Dict[str, Any]] = {}
    for col in evidence_cols:
        discretizers[col] = _build_discretizer_for_col(
            bn=bn,
            col=col,
            reference_df=ref_df,
            fallback_df=df,
            bins=max(2, int(args.bins)),
        )

    infer = VariableElimination(bn)
    target_states = _target_state_names(bn, args.target_col)

    rows: List[Dict[str, Any]] = []
    overlays_written = 0
    overlay_limit = int(args.max_overlay_graphs)
    overlay_unlimited = overlay_limit <= 0

    if not args.no_graphs:
        structure_png = out_dir / "bn_graph_inference_structure.png"
        _draw_structure_graph(nodes, edges, structure_png)
        log(f"Wrote {structure_png}")

    for idx, row in df.iterrows():
        pid = _normalize_person_id_text(row.get("person_id"), fallback=f"row_{idx}")

        evidence_states: Dict[str, int] = {}
        for col in evidence_cols:
            spec = discretizers[col]
            code = _encode_evidence_value(row.get(col), spec)
            if code is None:
                continue
            evidence_states[col] = int(code)

        if not evidence_states:
            log(f"[WARN] person_id={pid} has no valid evidence states; skipping posterior query.")
            continue

        try:
            q = infer.query(variables=[args.target_col], evidence=evidence_states)
            dist = _extract_query_values(q, args.target_col)
        except Exception as e:
            log(f"[WARN] inference failed for person_id={pid}: {e}")
            continue

        if dist.size == 0:
            log(f"[WARN] empty posterior for person_id={pid}; skipping.")
            continue

        if len(target_states) != int(dist.size):
            target_states_local = [str(i) for i in range(int(dist.size))]
        else:
            target_states_local = target_states

        posterior = {target_states_local[i]: float(dist[i]) for i in range(int(dist.size))}
        best_i = int(np.argmax(dist))
        pred_state = target_states_local[best_i]
        pred_prob = float(dist[best_i])

        out = {
            "person_id": pid,
            "target_col": args.target_col,
            "pred_state": pred_state,
            "pred_prob": pred_prob,
            "evidence_used": json.dumps(json_safe(evidence_states), ensure_ascii=False),
            "n_evidence": int(len(evidence_states)),
        }
        for s_name, prob in posterior.items():
            out[f"p_{args.target_col}_{s_name}"] = float(prob)
        rows.append(out)

        if not args.no_graphs and (overlay_unlimited or overlays_written < overlay_limit):
            overlay_png = out_dir / f"bn_graph_inference_overlay_{_safe_name(pid)}.png"
            _draw_overlay_graph(
                nodes=nodes,
                edges=edges,
                target_col=args.target_col,
                person_id=pid,
                evidence_states=evidence_states,
                posterior=posterior,
                out_png=overlay_png,
            )
            overlays_written += 1

    if not rows:
        raise SystemExit(
            "No posterior rows were produced. Ensure evidence columns are populated and compatible with BN nodes."
        )

    out_df = pd.DataFrame(rows)
    out_csv = out_dir / "bn_posteriors.csv"
    out_df.to_csv(out_csv, index=False)

    out_json = out_dir / "bn_posteriors.json"
    payload = {
        "input_csv": str(csv_path),
        "bn_model": str(bn_path),
        "reference_csv": str(ref_path),
        "target_col": args.target_col,
        "evidence_suffix": args.evidence_suffix,
        "evidence_cols": evidence_cols,
        "rows": out_df.to_dict(orient="records"),
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(json_safe(payload), f, indent=2)

    discretizer_json = out_dir / "bn_inference_discretizers.json"
    with open(discretizer_json, "w", encoding="utf-8") as f:
        json.dump(json_safe(discretizers), f, indent=2)

    log(f"Wrote {out_csv}")
    log(f"Wrote {out_json}")
    log(f"Wrote {discretizer_json}")
    if not args.no_graphs:
        log(f"Overlay graphs written: {overlays_written}")


if __name__ == "__main__":
    main()

