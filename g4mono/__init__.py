"""g4mono: G-quadruplex formation, monomorphism, and topology analyzer (11-100 nt)."""

from .analyzer import analyze_sequence
from .features import encode_sequence_padded, extract_features
from .heuristic import (
    G4Result,
    MAX_SEQ_LEN,
    MIN_SEQ_LEN,
    TOPOLOGY_CLASSES,
    predict_topology_heuristic,
)

__all__ = [
    "G4Result",
    "MIN_SEQ_LEN",
    "MAX_SEQ_LEN",
    "TOPOLOGY_CLASSES",
    "analyze_sequence",
    "extract_features",
    "encode_sequence_padded",
    "predict_topology_heuristic",
]
__version__ = "0.2.0"
