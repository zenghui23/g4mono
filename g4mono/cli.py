"""Command-line interface for g4mono."""

import argparse
import json
import sys

from .analyzer import analyze_sequence


def main() -> None:
    """Parse CLI arguments and display G4 analysis results."""
    parser = argparse.ArgumentParser(
        prog="g4mono",
        description="Predict G-quadruplex formation and single-conformation likelihood for short DNA/RNA (11-50 nt).",
    )
    parser.add_argument("sequence", help="Short DNA or RNA sequence (5' -> 3', 11-50 nt).")
    parser.add_argument(
        "-t",
        "--type",
        choices=["auto", "DNA", "RNA"],
        default="auto",
        help="Nucleic acid type (default: auto-detect).",
    )
    parser.add_argument("--json", action="store_true", help="Output result as JSON.")
    args = parser.parse_args()

    try:
        res = analyze_sequence(args.sequence, na_type=args.type)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    if args.json:
        print(json.dumps(res.__dict__, indent=2))
        return

    print(f"Sequence ({res.na_type}, {len(res.sequence)} nt): {res.sequence}")
    print(f"Can form G4:          {'YES' if res.can_form_g4 else 'NO'} (Score: {res.g4_score})")
    print(f"Single Conformation:  {'YES' if res.is_single_conformation else 'NO'} (Score: {res.monomorphism_score})")
    print(f"Predicted Topology:   {res.predicted_topology}")
    print("Structural Notes:")
    for note in res.reasons:
        print(f"  - {note}")


if __name__ == "__main__":
    main()
