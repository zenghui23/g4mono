"""Feature engineering and fixed-length encoding utilities for ML/DL training."""

import re
from typing import Dict, List

from .heuristic import (
    MAX_SEQ_LEN,
    calculate_g4hunter_score,
    detect_na_type,
    extract_tracts_and_loops,
    validate_sequence,
)

BASE_TO_IDX = {"A": 0, "G": 1, "C": 2, "T": 3, "U": 3}


def extract_features(sequence: str, na_type: str = "auto", cation: str = "K+") -> Dict[str, float]:
    """Extract numerical biophysical features from a short DNA/RNA sequence (11-50 nt)."""
    detected_type = detect_na_type(sequence, na_type)
    seq = validate_sequence(sequence, detected_type)
    length = len(seq)
    tracts, loops = extract_tracts_and_loops(seq, min_g=3)

    tract_lens = [len(t) for t in tracts] if tracts else [0]
    loop_lens = [len(lp) for lp in loops] if loops else [0]

    return {
        "seq_len": float(length),
        "is_rna": 1.0 if detected_type == "RNA" else 0.0,
        "cation_k": 1.0 if cation.upper() == "K+" else 0.0,
        "cation_na": 1.0 if cation.upper() == "NA+" else 0.0,
        "g4hunter_score": calculate_g4hunter_score(seq),
        "g_ratio": seq.count("G") / length,
        "c_ratio": seq.count("C") / length,
        "gc_content": (seq.count("G") + seq.count("C")) / length,
        "num_g3_tracts": float(len(tracts)),
        "tract_len_min": float(min(tract_lens)),
        "tract_len_max": float(max(tract_lens)),
        "tract_len_diff": float(max(tract_lens) - min(tract_lens)),
        "loop_len_min": float(min(loop_lens)),
        "loop_len_max": float(max(loop_lens)),
        "loop_len_mean": sum(loop_lens) / len(loop_lens),
        "has_g_in_loop": 1.0 if any("G" in lp for lp in loops) else 0.0,
        "max_g_run": float(max((len(m.group(0)) for m in re.finditer(r"G+", seq)), default=0)),
    }


def encode_sequence_padded(sequence: str, max_len: int = MAX_SEQ_LEN) -> List[List[int]]:
    """Convert a <=50 nt DNA/RNA sequence into a fixed (max_len, 4) one-hot matrix with 3' zero-padding."""
    seq = re.sub(r"\s+", "", sequence.upper())
    if len(seq) > max_len:
        raise ValueError(f"Sequence length ({len(seq)}) exceeds max_len={max_len}.")

    matrix = [[0, 0, 0, 0] for _ in range(max_len)]
    for i, base in enumerate(seq):
        if base in BASE_TO_IDX:
            matrix[i][BASE_TO_IDX[base]] = 1
    return matrix
