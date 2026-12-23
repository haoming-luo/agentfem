"""Shared physical declaration. No model weights or executable solver."""

import numpy as np
from agentfem import learning

DEFAULT_HOT = 450.0  # K, shared by the standalone case and the review client
stations = np.linspace(0.1, 0.9, 5)
signature = learning.FieldSignature(
    layout="steady-slab:1x0.2m:midline:x0.1-to-0.9",
    inputs=(learning.FieldEncoding("hot", "input", "K", shape=()),),
    outputs=(
        learning.FieldEncoding(
            "temperature",
            "output",
            "K",
            shape=(5,),
            representation="point_samples",
            metadata={"x_m": stations.tolist(), "y_m": 0.1},
        ),
    ),
)


def request(hot):
    if not (300 < hot <= 600):
        raise ValueError("Set 300 < hot <= 600 K.")
    return {"hot": np.array([hot], dtype=np.float64)}


def exact(hot):
    return 300 + (hot - 300) * stations
