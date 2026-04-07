from sklearn.compose import _column_transformer as ct

from shared.sklearn_compat import ensure_sklearn_pickle_compat


def test_ensure_sklearn_pickle_compat_installs_remainder_cols_list_when_missing():
    sentinel = object()
    had_attr = hasattr(ct, "_RemainderColsList")
    original = getattr(ct, "_RemainderColsList", sentinel)

    try:
        if had_attr:
            delattr(ct, "_RemainderColsList")

        changed = ensure_sklearn_pickle_compat()
        assert changed is True
        assert hasattr(ct, "_RemainderColsList")

        cls = getattr(ct, "_RemainderColsList")
        obj = cls(["a", "b"])
        assert list(obj) == ["a", "b"]
    finally:
        if had_attr:
            setattr(ct, "_RemainderColsList", original)
        elif hasattr(ct, "_RemainderColsList"):
            delattr(ct, "_RemainderColsList")

