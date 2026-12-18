"""Command-line interface for g4mono."""

import argparse
import json
import sys

from .analyzer import analyze_sequence


def main() -> None:
    """Parse CLI arguments and display G4 analysis results."""
    parser = argparse.ArgumentParser(
        prog="g4mono",
        description=(
            "Predict G-quadruplex formation, single-conformation likelihood, and topology "
            "(Parallel/Antiparallel/Hybrid) for DNA/RNA sequences (11-100 nt)."
        ),
    )
    parser.add_argument("sequence", help="DNA or RNA sequence (5' -> 3', 11-100 nt).")
    parser.add_argument(
        "-t",
        "--type",
        choices=["auto", "DNA", "RNA"],
        default="auto",
        help="Nucleic acid type (default: auto-detect).",
    )
    parser.add_argument(
        "-c",
        "--cation",
        default="K+",
        help="Experimental cation condition, e.g. K+, Na+, or Unknown (default: K+).",
    )
    parser.add_argument(
        "-m",
        "--mode",
        choices=["heuristic", "ml"],
        default="heuristic",
        help="Prediction backend (default: heuristic).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Path to a trained joblib model bundle (required when --mode ml).",
    )
    parser.add_argument("--json", action="store_true", help="Output result as JSON.")
    args = parser.parse_args()

    try:
        res = analyze_sequence(
            args.sequence,
            na_type=args.type,
            cation=args.cation,
            mode=args.mode,
            model_path=args.model,
        )
    except (ValueError, FileNotFoundError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    if args.json:
        print(json.dumps(res.__dict__, indent=2))
        return

    print(f"Sequence ({res.na_type}, {len(res.sequence)} nt, backend={res.backend}): {res.sequence}")
    print(f"Can form G4:          {'YES' if res.can_form_g4 else 'NO'} (Score: {res.g4_score})")
    print(f"Single Conformation:  {'YES' if res.is_single_conformation else 'NO'} (Score: {res.monomorphism_score})")
    print(f"Predicted Topology:   {res.predicted_topology}")
    if res.can_form_g4 and res.topology_probabilities:
        prob_str = ", ".join(f"{k}: {v:.3f}" for k, v in res.topology_probabilities.items())
        print(f"Topology Probs:       {prob_str}")
    print("Structural Notes:")
    for note in res.reasons:
        print(f"  - {note}")


if __name__ == "__main__":
    main()
