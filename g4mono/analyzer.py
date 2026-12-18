"""Unified analysis entry point supporting heuristic baseline and future ML models."""

from typing import Literal, Optional

from .heuristic import G4Result, analyze_heuristic

PredictionMode = Literal["heuristic", "ml"]


def analyze_sequence(
    sequence: str,
    na_type: str = "auto",
    mode: PredictionMode = "heuristic",
    model_path: Optional[str] = None,
) -> G4Result:
    """
    Predict G-quadruplex formation and single-conformation likelihood for a 11-50 nt sequence.

    Args:
        sequence: Short DNA or RNA sequence (5' -> 3', 11-50 nt).
        na_type: Nucleic acid type ('auto', 'DNA', or 'RNA').
        mode: Prediction backend ('heuristic' or 'ml').
        model_path: Path to a trained joblib model file when mode='ml'.
    """
    if mode == "heuristic":
        return analyze_heuristic(sequence, na_type=na_type)

    if mode == "ml":
        if not model_path:
            raise ValueError("Please provide 'model_path' when using mode='ml'.")
        raise NotImplementedError(
            "ML inference will be enabled after training a model with scripts/train.py."
        )

    raise ValueError(f"Unsupported mode: {mode}")
