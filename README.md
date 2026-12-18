# g4mono

![CI](https://img.shields.io/badge/build-passing-brightgreen)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A lightweight, ML-ready Python tool to predict whether a short **DNA or RNA oligonucleotide (11–50 nt)** can fold into an intramolecular **G-quadruplex (G4)** and whether it adopts a **single predominant conformation (monomorphic)** vs. polymorphic mixtures.

> **Scope:** `g4mono` is specifically designed for short nucleic acid sequences (11–50 nt) to focus on single intramolecular G4 folding without tandem G4 interference.

## Features

- **Zero-dependency heuristic baseline** for immediate G4 formation and monomorphism scoring.
- **DNA & RNA support** with automatic nucleic acid detection and RNA 2'-OH parallel-lock awareness.
- **ML-ready architecture** including biophysical feature extraction, fixed-length `(50, 4)` one-hot encoding, and a two-stage training script (`scripts/train.py`).

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/g4mono.git
cd g4mono
pip install -e .
```

To install optional dependencies for training machine learning models or running tests:

```bash
pip install -e ".[ml,dev]"
```

## Quick Start

### Command-Line Interface (CLI)

```bash
g4mono GGGTAGGGTAGGGTAGGG
g4mono GGGUUGGGUUGGGUUGGG --type RNA --json
```

### Python API

```python
from g4mono import analyze_sequence

result = analyze_sequence("GGGTGGGAGGGTTGGG")
print("Can form G4:", result.can_form_g4)
print("Single conformation:", result.is_single_conformation)
print("Predicted topology:", result.predicted_topology)
```

## Training Your Own Model

Prepare a CSV dataset following `data/sample_dataset.csv` and run:

```bash
python scripts/train.py --data data/sample_dataset.csv --output models/g4mono_rf.joblib
```

## Roadmap

- [x] **v0.1**: Biophysical heuristic baseline for 11–50 nt DNA/RNA sequences.
- [ ] **v0.2**: Supervised ML model trained on curated experimental 1D ¹H NMR / CD / PDB datasets.
- [ ] **v0.3**: Sequence-cluster-aware cross-validation (`GroupKFold`) and batch FASTA/CSV prediction.

## Disclaimer

The current heuristic baseline relies on sequence-derived biophysical rules. Experimental validation (e.g., 1D ¹H NMR imino proton spectra, CD spectroscopy, or native PAGE) is recommended for high-resolution structural confirmation.

## License

MIT
