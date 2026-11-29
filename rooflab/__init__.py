"""rooflab: Cross-hardware roofline-driven local LLM optimization lab.

This package provides the canonical ``rooflab`` namespace (``python3 -m rooflab``
and ``rooflab <cmd>``) backed by ``orion_opt_lab`` for full backwards compatibility.
"""

from __future__ import annotations

import orion_opt_lab as _impl

__all__ = list(getattr(_impl, "__all__", []))
__version__ = "0.4.1"


def __getattr__(name: str):
    return getattr(_impl, name)
