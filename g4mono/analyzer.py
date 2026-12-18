"""Unified analysis entry point supporting heuristic baseline and trained ML models."""

from typing import Literal, Optional

from .heuristic import G4Result, analyze_heuristic
from .ml_predictor import predict_with_ml

PredictionMode = Literal["heuristic", "ml"]


def analyze_sequence(
    sequence: str,
    na_type: str = "auto",
    cation: str = "K+",
    mode: PredictionMode = "heuristic",
    model_path: Optional[str] = None,
) -> G4Result:
    """
    Predict G-quadruplex formation, monomorphism, and topology for an 11-100 nt sequence.

    Args:
        sequence: DNA or RNA sequence (5' -> 3', 11-100 nt).
        na_type: Nucleic acid type ('auto', 'DNA', or 'RNA').
        cation: Experimental cation condition (e.g., 'K+', 'Na+', or 'Unknown').
        mode: Prediction backend ('heuristic' or 'ml').
        model_path: Path to a trained joblib model bundle when mode='ml'.
    """
    if mode == "heuristic":
        return analyze_heuristic(sequence, na_type=na_type, cation=cation)

    if mode == "ml":
        if not model_path:
            raise ValueError("Please provide 'model_path' when using mode='ml'.")
        return predict_with_ml(
            sequence,
            model_path=model_path,
            na_type=na_type,
            cation=cation,
        )

    raise ValueError(f"Unsupported mode: {mode}")
