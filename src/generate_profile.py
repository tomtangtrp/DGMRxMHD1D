# annotations postpone the evaluation of type hints to runtime, 
# which allows for forward references and can improve performance in some cases.
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PROFILE_DIRECTORY = Path(__file__).resolve().parents[1] / "profiles"

PROFILE_ID = 18
DEFAULT_VOLUMES = (2, 4, 8, 16, 32, 64, 128)
PLASMA_EDGE = 1.0
WALL = 1.5
ASPECT = 2.0
THETA_0 = np.pi / 6.0
CURRENT_MAGNITUDE = 0.5  # Set mu_0=1; magnitude of the regional volume current
TOTAL_PRESSURE = 9.0 / 8.0

def ideal_fields(x):
    """
    Computes ideal MHD fields components B_y, Bz, and p on [0,1]
    """
    x = np.asarray(x, dtype=np.float64)
    if np.any(~np.isfinite(x)) or np.any((x < 0.0) | (x > PLASMA_EDGE)):
        raise ValueError("ideal_fields expects finite plasma coordinates in [0,1]")
    modB = 1.0 + x/2.0 # sqrt(By^2 + Bz^2_
    theta = THETA_0 + np.log1p(x / 2.0)
    return (
        modB * np.sin(theta),  # By
        modB * np.cos(theta),  # Bz
        TOTAL_PRESSURE - 0.5 * modB**2 # p
    )

def generate_profile(num_plasma:int) -> pd.DataFrame:
    raise NotImplementedError("Regional profile generation is not implemented yet.")
