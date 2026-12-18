"""g4mono: G-quadruplex formation and monomorphism analyzer for short DNA/RNA (11-50 nt)."""

from .analyzer import analyze_sequence
from .features import encode_sequence_padded, extract_features
from .heuristic import G4Result, MAX_SEQ_LEN, MIN_SEQ_LEN

__all__ = [
    "G4Result",
    "MIN_SEQ_LEN",
    "MAX_SEQ_LEN",
    "analyze_sequence",
    "extract_features",
    "encode_sequence_padded",
]
__version__ = "0.1.0"
