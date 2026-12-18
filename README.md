# g4mono

![CI](https://img.shields.io/badge/build-passing-brightgreen)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A lightweight, ML-ready Python tool to predict whether a **DNA or RNA sequence (11–100 nt)** can fold into a **G-quadruplex (G4)**, whether it adopts a **single predominant conformation (monomorphic)** vs. polymorphic mixtures, and which **topology (`Parallel`, `Antiparallel`, or `Hybrid`)** it is likely to adopt.

> **Scope:** `g4mono` v0.2.0 supports sequences from **11 to 100 nt**, including sliding-window G4 detection for longer sequences with flanking regions.

## Features

- **Three-task prediction**:
  1. **G4 Formation** (`can_form_g4`: Yes/No + G4Hunter-inspired score)
  2. **Conformational Monomorphism** (`is_single_conformation`: Single vs. Polymorphic + score)
  3. **G4 Conformation / Topology** (`Parallel`, `Antiparallel`, or `Hybrid` + per-class probabilities)
- **Zero-dependency heuristic baseline** with DNA/RNA detection, RNA 2'-OH locking, cation awareness (`K+` / `Na+`), and 25-nt sliding-window scoring for sequences up to 100 nt.
- **ML-ready three-stage pipeline**:
  - 27 biophysical numerical features (`extract_features`)
  - Fixed-length `(100, 4)` one-hot encoding (`encode_sequence_padded`)
  - Three-stage training script (`scripts/train.py`) and integrated ML inference (`mode="ml"`)

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/g4mono.git
cd g4mono
pip install -e .
```

To install optional dependencies for machine learning training/inference and unit testing:

```bash
pip install -e ".[ml,dev]"
```

## Quick Start

### Command-Line Interface (CLI)

```bash
# Heuristic baseline (zero external dependencies)
g4mono GGGTAGGGTAGGGTAGGG --cation K+
g4mono AGGGTTAGGGTTAGGGTTAGGG --cation Na+ --json
g4mono GGGUUGGGUUGGGUUGGG --type RNA

# Supervised ML inference (after training a model)
g4mono GGGTAGGGTAGGGTAGGG --mode ml --model models/g4mono_rf.joblib --cation K+
```

> **Windows PATH note:** If `g4mono` or `pytest` is not recognized in PowerShell, invoke them with `python -m g4mono.cli ...` and `python -m pytest -v`.

### Python API

```python
from g4mono import analyze_sequence

# Heuristic baseline
result = analyze_sequence("AGGGTTAGGGTTAGGGTTAGGG", cation="K+")
print("Can form G4:", result.can_form_g4)
print("Single conformation:", result.is_single_conformation)
print("Predicted topology:", result.predicted_topology)
print("Topology probabilities:", result.topology_probabilities)

# ML model inference
ml_result = analyze_sequence(
    "GGGTGGGAGGGTTGGG",
    cation="K+",
    mode="ml",
    model_path="models/g4mono_rf.joblib",
)
```

## Dataset Format (`data/dataset.csv`)

`data/dataset.csv` merges the original benchmark examples and curated experimental entries (13 sequences total). To add new data, keep the following columns:

```csv
sequence,na_type,cation,can_form_g4,is_single_conformation,topology,source
GGGTGGGAGGGTTGGG,DNA,K+,1,1,Parallel,PDB:1XAV_like
AGGGTTAGGGTTAGGGTTAGGG,DNA,K+,1,0,Hybrid,Human_Telomere_K
```

- `sequence`: 11–100 nt DNA (`A/T/G/C`) or RNA (`A/U/G/C`) sequence (5' -> 3').
- `na_type`: `DNA`, `RNA`, or `auto`.
- `cation`: Experimental cation condition (`K+`, `Na+`, or `Unknown`).
- `can_form_g4`: `1` (forms G4) or `0` (non-G4).
- `is_single_conformation`: `1` (monomorphic) or `0` (polymorphic or non-G4).
- `topology`: `Parallel`, `Antiparallel`, `Hybrid`, `Polymorphic` (mixed/unspecified), or `Non-G4`.
- `source`: PDB ID, literature reference, or internal sample identifier.

## Training the Three-Stage ML Model

```bash
python scripts/train.py --data data/dataset.csv --output models/g4mono_rf.joblib
```

To exclude cation indicator features (recommended when positive and negative samples come from imbalanced buffer conditions):

```bash
python scripts/train.py --data data/dataset.csv --output models/g4mono_rf_seqonly.joblib --exclude-cation
```

`scripts/train.py` automatically handles small datasets and missing topology classes by skipping cross-validation when any class has fewer than 2 samples, and reports which classes are still missing.

## Roadmap

- [x] **v0.1**: Biophysical heuristic baseline for 11–50 nt DNA/RNA sequences.
- [x] **v0.2**: Extended length limit (11–100 nt), merged dataset (`data/dataset.csv`), three-class topology prediction (`Parallel` / `Antiparallel` / `Hybrid`), and end-to-end ML inference (`mode="ml"`).
- [ ] **v0.3**: Expand curated `Antiparallel`, `Hybrid`, and `K+` negative datasets; add sequence-cluster-aware cross-validation (`GroupKFold`).
- [ ] **v0.4**: Batch FASTA/CSV prediction and optional PyTorch 1D-CNN model for `(100, 4)` inputs.

## Disclaimer

The heuristic baseline relies on sequence-derived biophysical rules, and models trained on small datasets should be treated as preliminary prototypes. Experimental validation (e.g., 1D ¹H NMR imino proton spectra, CD spectroscopy, or native PAGE) is recommended for structural confirmation.

## License

MIT
