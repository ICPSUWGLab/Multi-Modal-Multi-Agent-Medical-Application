import pandas as pd

from bn.infer_bn_from_outputs import (
    _build_node_annotations,
    _detect_used_evidence_cols,
    _filter_graph_scope,
)


def test_detect_used_evidence_cols_from_non_null_confidence_values():
    df = pd.DataFrame(
        {
            "person_id": ["p1", "p2"],
            "m1_confidence": [0.91, None],
            "m2_confidence": [None, None],
            "m3_confidence": [None, 0.66],
        }
    )

    used = _detect_used_evidence_cols(df, ["m1_confidence", "m2_confidence", "m3_confidence"])
    assert used == ["m1_confidence", "m3_confidence"]


def test_filter_graph_scope_keeps_only_used_nodes_target_and_internal_edges():
    nodes = ["m1_confidence", "m2_confidence", "target", "other"]
    edges = [
        ("m1_confidence", "target"),
        ("m2_confidence", "target"),
        ("m1_confidence", "other"),
    ]

    scoped_nodes, scoped_edges = _filter_graph_scope(
        nodes,
        edges,
        target_col="target",
        used_evidence_cols=["m1_confidence"],
    )

    assert scoped_nodes == ["m1_confidence", "target"]
    assert scoped_edges == [("m1_confidence", "target")]


def test_graph_scope_differs_for_different_request_model_coverage():
    nodes = ["m1_confidence", "m2_confidence", "target"]
    edges = [
        ("m1_confidence", "target"),
        ("m2_confidence", "target"),
    ]

    request_a = pd.DataFrame({"m1_confidence": [0.8], "m2_confidence": [None]})
    request_b = pd.DataFrame({"m1_confidence": [None], "m2_confidence": [0.7]})

    used_a = _detect_used_evidence_cols(request_a, ["m1_confidence", "m2_confidence"])
    used_b = _detect_used_evidence_cols(request_b, ["m1_confidence", "m2_confidence"])

    scoped_nodes_a, scoped_edges_a = _filter_graph_scope(
        nodes,
        edges,
        target_col="target",
        used_evidence_cols=used_a,
    )
    scoped_nodes_b, scoped_edges_b = _filter_graph_scope(
        nodes,
        edges,
        target_col="target",
        used_evidence_cols=used_b,
    )

    assert scoped_nodes_a == ["m1_confidence", "target"]
    assert scoped_nodes_b == ["m2_confidence", "target"]
    assert scoped_edges_a == [("m1_confidence", "target")]
    assert scoped_edges_b == [("m2_confidence", "target")]


def test_filter_graph_scope_keeps_used_nodes_missing_from_bn_as_isolated_nodes():
    nodes = ["m1_confidence", "target"]
    edges = [("m1_confidence", "target")]

    scoped_nodes, scoped_edges = _filter_graph_scope(
        nodes,
        edges,
        target_col="target",
        used_evidence_cols=["m1_confidence", "m4_confidence"],
    )

    assert scoped_nodes == ["m1_confidence", "target", "m4_confidence"]
    assert scoped_edges == [("m1_confidence", "target")]


def test_build_node_annotations_includes_model_pred_conf_and_target_posterior():
    row = pd.Series({"m1_confidence": 0.81234})
    out = _build_node_annotations(
        graph_nodes=["m1_confidence", "m4_confidence", "target"],
        evidence_states={"m1_confidence": 2},
        row=row,
        target_col="target",
        pred_state="1",
        pred_prob=0.9231,
        model_predictions_by_prefix={"m1": {"pred_label": 1, "pred_class": "yes", "confidence": 0.81234}},
    )

    assert out["m1_confidence"] == "pred=1 | conf=0.812"
    assert out["m4_confidence"] == "pred=NA | conf=NA"
    assert out["target"] == "pred=1 (0.923)"

