"""Feature engineering and fixed-length encoding utilities for ML/DL training (11-100 nt)."""

import math
import re
from typing import Dict, List

from .heuristic import (
    DEFAULT_WINDOW_LEN,
    MAX_SEQ_LEN,
    _select_best_core_window,
    calculate_g4hunter_score,
    calculate_max_window_g4hunter_score,
    detect_na_type,
    extract_tracts_and_loops,
    validate_sequence,
)

BASE_TO_IDX = {"A": 0, "G": 1, "C": 2, "T": 3, "U": 3}


def _std(values: List[int]) -> float:
    """Compute population standard deviation for a non-empty list of integers."""
    if len(values) <= 1:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / len(values)
    return math.sqrt(variance)


def extract_features(sequence: str, na_type: str = "auto", cation: str = "K+") -> Dict[str, float]:
    """Extract 27 numerical biophysical features from a DNA/RNA sequence (11-100 nt)."""
    detected_type = detect_na_type(sequence, na_type)
    seq = validate_sequence(sequence, detected_type)
    cation_norm = str(cation).upper().strip() if cation is not None else "UNKNOWN"

    length = len(seq)
    tracts, loops = extract_tracts_and_loops(seq, min_g=3)
    tracts_g2, _ = extract_tracts_and_loops(seq, min_g=2)
    core_tracts, core_loops, _ = _select_best_core_window(tracts, loops)

    tract_lens = [len(t) for t in tracts] if tracts else [0]
    core_loop_lens = [len(lp) for lp in core_loops] if core_loops else [0]
    all_loop_seq = "".join(core_loops)

    if len(core_tracts) == 4 and len(core_loops) == 3:
        core_motif_span = sum(len(t) for t in core_tracts) + sum(len(lp) for lp in core_loops)
        flanking_len = max(0, length - core_motif_span)
    else:
        core_motif_span = 0
        flanking_len = length

    tu_count = seq.count("T") + seq.count("U")
    loop_tu_ratio = (
        (all_loop_seq.count("T") + all_loop_seq.count("U")) / len(all_loop_seq)
        if all_loop_seq
        else 0.0
    )
    frac_short_loops = (
        sum(1 for lp_len in core_loop_lens if lp_len <= 2) / len(core_loop_lens)
        if core_loops
        else 0.0
    )

    return {
        "seq_len": float(length),
        "is_rna": 1.0 if detected_type == "RNA" else 0.0,
        "cation_k": 1.0 if cation_norm == "K+" else 0.0,
        "cation_na": 1.0 if cation_norm == "NA+" else 0.0,
        "g4hunter_score": calculate_g4hunter_score(seq),
        "g4hunter_max_window": calculate_max_window_g4hunter_score(seq, DEFAULT_WINDOW_LEN),
        "g_ratio": seq.count("G") / length,
        "c_ratio": seq.count("C") / length,
        "a_ratio": seq.count("A") / length,
        "tu_ratio": tu_count / length,
        "gc_content": (seq.count("G") + seq.count("C")) / length,
        "num_g3_tracts": float(len(tracts)),
        "num_g2_tracts": float(len(tracts_g2)),
        "tract_len_min": float(min(tract_lens)),
        "tract_len_max": float(max(tract_lens)),
        "tract_len_diff": float(max(tract_lens) - min(tract_lens)),
        "loop_len_min": float(min(core_loop_lens)),
        "loop_len_max": float(max(core_loop_lens)),
        "loop_len_mean": sum(core_loop_lens) / len(core_loop_lens),
        "loop_len_std": _std(core_loop_lens),
        "total_loop_len": float(sum(core_loop_lens)),
        "frac_short_loops_le2": frac_short_loops,
        "has_g_in_loop": 1.0 if any("G" in lp for lp in loops) else 0.0,
        "loop_tu_ratio": loop_tu_ratio,
        "max_g_run": float(max((len(m.group(0)) for m in re.finditer(r"G+", seq)), default=0)),
        "core_motif_span": float(core_motif_span),
        "flanking_len": float(flanking_len),
    }


def encode_sequence_padded(sequence: str, max_len: int = MAX_SEQ_LEN) -> List[List[int]]:
    """Convert a <=100 nt DNA/RNA sequence into a fixed (max_len, 4) one-hot matrix with 3' zero-padding."""
    seq = re.sub(r"\s+", "", str(sequence).upper())
    if len(seq) > max_len:
        raise ValueError(f"Sequence length ({len(seq)}) exceeds max_len={max_len}.")

    matrix = [[0, 0, 0, 0] for _ in range(max_len)]
    for i, base in enumerate(seq):
        if base in BASE_TO_IDX:
            matrix[i][BASE_TO_IDX[base]] = 1
    return matrix
