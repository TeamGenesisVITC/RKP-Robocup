"""Import the approved follow policy without copying or modifying it.

``follow_demo`` is a namespace package next to ``fusion``.  Put the repository
root on ``sys.path`` and import the real module, then let the fusion controller
reuse its ``Gains`` / ``FollowPolicy`` / ``clamp`` / ``command_of`` objects.
"""

from __future__ import annotations

import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from follow_demo.policy import (  # noqa: E402  (path is prepared above)
    Gains,
    FollowPolicy,
    clamp,
    command_of,
    load_gains,
)

DEFAULT_GAINS_PATH = os.path.join(_REPO_ROOT, "follow_demo", "gains.json")


def default_gains() -> Gains:
    """The fitted follow_demo gains, or the policy defaults if unavailable."""
    try:
        if os.path.exists(DEFAULT_GAINS_PATH):
            return load_gains(DEFAULT_GAINS_PATH)
    except Exception:
        pass
    return Gains()


__all__ = [
    "Gains",
    "FollowPolicy",
    "clamp",
    "command_of",
    "load_gains",
    "DEFAULT_GAINS_PATH",
    "default_gains",
]
