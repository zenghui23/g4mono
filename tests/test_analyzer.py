"""Unit tests for g4mono sequence analysis and feature utilities."""

import pytest

from g4mono import analyze_sequence, encode_sequence_padded, extract_features


def test_cmyc_like_single_conformation():
    res = analyze_sequence("GGGTGGGAGGGTTGGG")
    assert res.na_type == "DNA"
    assert res.can_form_g4 is True
    assert res.is_single_conformation is True
    assert "Parallel" in res.predicted_topology


def test_polymorphic_extra_tracts():
    res = analyze_sequence("GGGGTTAGGGTTAGGGTTAGGGTTAGGG")
    assert res.can_form_g4 is True
    assert res.is_single_conformation is False


def test_rna_g4_detection():
    res = analyze_sequence("GGGUUGGGUUGGGUUGGG")
    assert res.na_type == "RNA"
    assert res.can_form_g4 is True
    assert res.is_single_conformation is True


def test_non_g4_sequence():
    res = analyze_sequence("ATCGATCGATCGATCG")
    assert res.can_form_g4 is False
    assert res.is_single_conformation is False


def test_sequence_too_short():
    with pytest.raises(ValueError, match="between 11 and 50 nt"):
        analyze_sequence("GGGTTGGG")


def test_sequence_too_long():
    long_seq = "GGGTT" * 11  # 55 nt > 50 nt
    with pytest.raises(ValueError, match="between 11 and 50 nt"):
        analyze_sequence(long_seq)


def test_invalid_mixed_t_and_u():
    with pytest.raises(ValueError, match="both 'T' and 'U'"):
        analyze_sequence("GGGTTAGGGUUGGGTTAGGG")


def test_feature_extraction_and_padding():
    feats = extract_features("GGGTGGGAGGGTTGGG", na_type="DNA", cation="K+")
    assert feats["seq_len"] == 16.0
    assert feats["num_g3_tracts"] == 4.0
    assert feats["cation_k"] == 1.0

    encoded = encode_sequence_padded("GGGTGGGAGGGTTGGG")
    assert len(encoded) == 50
    assert len(encoded[0]) == 4
    assert encoded[0] == [0, 1, 0, 0]  # G
    assert encoded[49] == [0, 0, 0, 0]  # 3' zero-padding
