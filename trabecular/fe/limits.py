"""
trabecular.fe.limits
====================
Optional limits for a server that several people share. Both are off unless
they are set, so scripts and private installations behave as before.

    TRABECULAR_FE_MAX_VOXELS=310000   refuse a micro-FE model with more bone
                                      voxels than this (96^3 at BV/TV 0.35 has
                                      306,000 and needs about 5.5 GB)
    TRABECULAR_FE_ONE_AT_A_TIME=1     run one micro-FE model at a time; others
                                      wait for their turn
"""
from __future__ import annotations

import os
import threading
from contextlib import contextmanager

import numpy as np

_turn = threading.Lock()


class FELimitError(ValueError):
    """The model is larger than this server allows."""


@contextmanager
def server_limits(bone_mask):
    """Apply the limits above around one micro-FE run."""
    try:
        most = int(float(os.environ.get("TRABECULAR_FE_MAX_VOXELS", "") or 0))
    except ValueError:
        most = 0
    n = int(np.count_nonzero(bone_mask))
    if most > 0 and n > most:
        raise FELimitError(
            f"This model has {n:,} bone voxels. This server allows up to {most:,} for micro-FE. "
            "Choose a higher subsample factor or a smaller volume, or run BRIDGE on your own computer.")
    one = os.environ.get("TRABECULAR_FE_ONE_AT_A_TIME", "").strip().lower() in ("1", "true", "yes", "on")
    if not one:
        yield
        return
    with _turn:
        yield
