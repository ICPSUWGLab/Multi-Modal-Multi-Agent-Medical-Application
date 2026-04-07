from __future__ import annotations

from typing import Any


def ensure_sklearn_pickle_compat() -> bool:
    """Install lightweight sklearn pickle shims for cross-version loading.

    Some older sklearn-persisted pipelines reference private classes that are
    removed in newer versions (for example
    `sklearn.compose._column_transformer._RemainderColsList`).
    This function injects safe stand-ins so `joblib.load` can deserialize.

    Returns True if any shim was installed.
    """
    installed = False

    try:
        from sklearn.compose import _column_transformer as ct  # type: ignore
    except Exception:
        return False

    if not hasattr(ct, "_RemainderColsList"):

        class _RemainderColsList(list):
            """Compatibility stand-in for removed sklearn private class."""

            warning_was_emitted: bool = False

            def __init__(self, iterable: Any = ()):  # noqa: D401 - tiny shim
                try:
                    super().__init__(iterable)
                except Exception:
                    super().__init__()

            def __setstate__(self, state: Any) -> None:
                # Accept state payloads from older sklearn internals.
                if isinstance(state, dict):
                    for k, v in state.items():
                        setattr(self, str(k), v)

        setattr(ct, "_RemainderColsList", _RemainderColsList)
        installed = True

    return installed

