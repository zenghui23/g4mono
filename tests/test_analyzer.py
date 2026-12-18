"""Unit tests for g4mono sequence analysis, topology prediction, and ML pipeline."""

import math
from pathlib import Path
import subprocess
import sys

import pytest

from g4mono import (
    MAX_SEQ_LEN,
    TOPOLOGY_CLASSES,
    analyze_sequence,
    encode_sequence_padded,
    extract_features,
)


def test_cmyc_like_parallel_single_conformation():
    res = analyze_sequence("GGGTGGGAGGGTTGGG", cation="K+")
    assert res.na_type == "DNA"
    assert res.can_form_g4 is True
    assert res.is_single_conformation is True
    assert res.predicted_topology == "Parallel"
    assert set(res.topology_probabilities.keys()) == set(TOPOLOGY_CLASSES)
    assert math.isclose(sum(res.topology_probabilities.values()), 1.0, abs_tol=1e-3)


def test_human_telomere_hybrid_in_k_vs_antiparallel_in_na():
    seq = "AGGGTTAGGGTTAGGGTTAGGG"
    res_k = analyze_sequence(seq, cation="K+")
    assert res_k.can_form_g4 is True
    assert res_k.predicted_topology == "Hybrid"

    res_na = analyze_sequence(seq, cation="Na+")
    assert res_na.can_form_g4 is True
    assert res_na.predicted_topology == "Antiparallel"


def test_oxytricha_antiparallel_long_loops():
    seq = "GGGGTTTTGGGGTTTTGGGGTTTTGGGG"
    res = analyze_sequence(seq, cation="Na+")
    assert res.can_form_g4 is True
    assert res.predicted_topology == "Antiparallel"


def test_polymorphic_extra_tracts():
    res = analyze_sequence("GGGGTTAGGGTTAGGGTTAGGGTTAGGG")
    assert res.can_form_g4 is True
    assert res.is_single_conformation is False


def test_rna_g4_detection_parallel_locked():
    res = analyze_sequence("GGGUUGGGUUGGGUUGGG", cation="Na+")
    assert res.na_type == "RNA"
    assert res.can_form_g4 is True
    assert res.is_single_conformation is True
    assert res.predicted_topology == "Parallel"


def test_non_g4_sequence():
    res = analyze_sequence("GGCAGAUCUGAGCCUGGGAGCUCUCUGCC")  # PDB:1ANR
    assert res.na_type == "RNA"
    assert res.can_form_g4 is False
    assert res.is_single_conformation is False
    assert res.predicted_topology == "Non-G4"
    assert res.topology_probabilities == {cls: 0.0 for cls in TOPOLOGY_CLASSES}


def test_length_bounds_11_to_100():
    # Too short (< 11 nt)
    with pytest.raises(ValueError, match="between 11 and 100 nt"):
        analyze_sequence("GGGTTGGG")

    # Exactly 100 nt containing a canonical G4 core + AT flanking regions
    seq_100 = ("AT" * 21) + "GGGTGGGAGGGTTGGG" + ("AT" * 21)
    assert len(seq_100) == MAX_SEQ_LEN == 100
    res_100 = analyze_sequence(seq_100)
    assert res_100.can_form_g4 is True
    assert res_100.predicted_topology == "Parallel"
    assert res_100.monomorphism_score < 1.0  # Flanking length penalty (> 50 nt)
    assert any("100 nt > 50 nt" in note for note in res_100.reasons)

    # Too long (> 100 nt)
    with pytest.raises(ValueError, match="between 11 and 100 nt"):
        analyze_sequence("A" * 101)


def test_invalid_mixed_t_and_u():
    with pytest.raises(ValueError, match="both 'T' and 'U'"):
        analyze_sequence("GGGTTAGGGUUGGGTTAGGG")


def test_feature_extraction_and_100nt_padding():
    feats = extract_features("GGGTGGGAGGGTTGGG", na_type="DNA", cation="K+")
    assert len(feats) == 27
    assert feats["seq_len"] == 16.0
    assert feats["num_g3_tracts"] == 4.0
    assert feats["cation_k"] == 1.0
    assert feats["frac_short_loops_le2"] == 1.0

    encoded = encode_sequence_padded("GGGTGGGAGGGTTGGG")
    assert len(encoded) == 100
    assert len(encoded[0]) == 4
    assert encoded[0] == [0, 1, 0, 0]  # G
    assert encoded[99] == [0, 0, 0, 0]  # 3' zero-padding


def test_ml_train_and_inference_roundtrip(tmp_path: Path):
    pytest.importorskip("sklearn")
    pytest.importorskip("pandas")
    pytest.importorskip("joblib")

    data_path = Path(__file__).resolve().parent.parent / "data" / "dataset.csv"
    train_script = Path(__file__).resolve().parent.parent / "scripts" / "train.py"
    model_path = tmp_path / "g4mono_rf.joblib"

    proc = subprocess.run(
        [sys.executable, str(train_script), "--data", str(data_path), "--output", str(model_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert model_path.exists()
    assert "Model successfully saved" in proc.stdout

    res_pos = analyze_sequence("GGGTGGGAGGGTTGGG", cation="K+", mode="ml", model_path=str(model_path))
    assert res_pos.backend == "ml"
    assert set(res_pos.topology_probabilities.keys()) == set(TOPOLOGY_CLASSES)

    res_neg = analyze_sequence("UUAUAUAUAUAUAA", cation="Unknown", mode="ml", model_path=str(model_path))
    assert res_neg.backend == "ml"
    assert res_neg.can_form_g4 is False
    assert res_neg.predicted_topology == "Non-G4"
