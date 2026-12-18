"""Biophysical heuristic baseline for short DNA/RNA G-quadruplex analysis."""

from dataclasses import dataclass, field
import re
from typing import List, Literal, Tuple

NucleicAcidType = Literal["DNA", "RNA"]

MIN_SEQ_LEN = 11
MAX_SEQ_LEN = 50


@dataclass
class G4Result:
    """Structured output for a single DNA/RNA sequence evaluation."""

    sequence: str
    na_type: NucleicAcidType
    can_form_g4: bool
    is_single_conformation: bool
    g4_score: float
    monomorphism_score: float
    predicted_topology: str
    g_tracts: List[str]
    loops: List[str]
    reasons: List[str] = field(default_factory=list)


def detect_na_type(seq: str, na_type: str = "auto") -> NucleicAcidType:
    """Detect whether the input sequence is DNA or RNA."""
    seq_upper = seq.upper().strip()
    if na_type.upper() in ("DNA", "RNA"):
        return na_type.upper()  # type: ignore[return-value]
    if "U" in seq_upper and "T" in seq_upper:
        raise ValueError("Sequence contains both 'T' and 'U'. Please specify DNA or RNA explicitly.")
    return "RNA" if "U" in seq_upper else "DNA"


def validate_sequence(seq: str, na_type: NucleicAcidType) -> str:
    """Normalize whitespace/case and enforce valid bases and 11-50 nt length bounds."""
    clean_seq = re.sub(r"\s+", "", seq.upper())
    valid_chars = set("AUGC") if na_type == "RNA" else set("ATGC")
    invalid = set(clean_seq) - valid_chars
    if invalid:
        raise ValueError(f"Invalid characters for {na_type}: {sorted(invalid)}")
    if not (MIN_SEQ_LEN <= len(clean_seq) <= MAX_SEQ_LEN):
        raise ValueError(
            f"Sequence length must be between {MIN_SEQ_LEN} and {MAX_SEQ_LEN} nt "
            f"(got {len(clean_seq)} nt)."
        )
    return clean_seq


def calculate_g4hunter_score(seq: str) -> float:
    """Calculate a G4Hunter-inspired propensity score for a short sequence."""
    scores: List[int] = []
    i = 0
    n = len(seq)
    while i < n:
        ch = seq[i]
        if ch in ("G", "C"):
            j = i
            while j < n and seq[j] == ch:
                j += 1
            run_len = j - i
            # Cap single-run weight at 4; positive for G-runs, negative for competing C-runs
            val = min(run_len, 4) * (1 if ch == "G" else -1)
            scores.extend([val] * run_len)
            i = j
        else:
            scores.append(0)
            i += 1
    return round(sum(scores) / len(scores), 3) if scores else 0.0


def extract_tracts_and_loops(seq: str, min_g: int = 3) -> Tuple[List[str], List[str]]:
    """Extract consecutive G-tracts (length >= min_g) and intervening loop sequences."""
    matches = list(re.finditer(rf"G{{{min_g},}}", seq))
    tracts = [m.group(0) for m in matches]
    loops = [seq[matches[i].end() : matches[i + 1].start()] for i in range(len(matches) - 1)]
    return tracts, loops


def analyze_heuristic(sequence: str, na_type: str = "auto") -> G4Result:
    """Evaluate G4 formation and single-conformation likelihood using biophysical rules."""
    detected_type = detect_na_type(sequence, na_type)
    clean_seq = validate_sequence(sequence, detected_type)

    g4_score = calculate_g4hunter_score(clean_seq)
    tracts, loops = extract_tracts_and_loops(clean_seq, min_g=3)
    reasons: List[str] = []

    # Step 1: Assess intramolecular G4 formation capability
    has_canonical_motif = len(tracts) >= 4 and all(1 <= len(lp) <= 12 for lp in loops[:3])
    can_form_g4 = (g4_score >= 1.2 and len(tracts) >= 4) or (has_canonical_motif and g4_score >= 1.0)

    if not can_form_g4:
        reasons.append(f"Low G4 propensity (G4Hunter-like score={g4_score}, G3+ tracts={len(tracts)}).")
        return G4Result(
            sequence=clean_seq,
            na_type=detected_type,
            can_form_g4=False,
            is_single_conformation=False,
            g4_score=g4_score,
            monomorphism_score=0.0,
            predicted_topology="Non-G4",
            g_tracts=tracts,
            loops=loops,
            reasons=reasons,
        )

    # Step 2: Assess single-conformation (monomorphism) likelihood
    mono_score = 1.0

    # Factor A: Number of G-tracts (exactly 4 minimizes alternative folding)
    if len(tracts) > 4:
        penalty = min(0.45, 0.25 * (len(tracts) - 4))
        mono_score -= penalty
        reasons.append(
            f"Extra G-tracts detected ({len(tracts)}): risk of alternative folding / spare-tire registers."
        )

    # Factor B: G-tract length uniformity and register-shift risk
    tract_lengths = [len(t) for t in tracts]
    if len(set(tract_lengths)) > 1:
        mono_score -= 0.25
        reasons.append(f"Unequal G-tract lengths ({tract_lengths}): high risk of strand slippage.")
    elif any(length > 3 for length in tract_lengths):
        mono_score -= 0.15
        reasons.append(f"Long G-tracts ({tract_lengths}): potential register-shift heterogeneity.")

    # Factor C: Loop length and internal guanines
    loop_lengths = [len(lp) for lp in loops]
    if any(lp_len > 7 for lp_len in loop_lengths):
        mono_score -= 0.20
        reasons.append(f"Long loop(s) detected ({loop_lengths} nt): increases conformational flexibility.")
    if any("G" in lp for lp in loops):
        mono_score -= 0.15
        reasons.append("Loop contains isolated G base(s) that may participate in alternative tetrads.")

    # Factor D: Competing cytosines (Watson-Crick hairpin competition)
    c_ratio = clean_seq.count("C") / len(clean_seq)
    if c_ratio > 0.2:
        mono_score -= 0.20
        reasons.append(f"High cytosine content ({c_ratio:.0%}): potential competing duplex/hairpin structures.")

    # Factor E: RNA 2'-OH steric constraint vs. DNA loop-driven topology
    if detected_type == "RNA":
        mono_score = min(1.0, mono_score + 0.15)
        topology = "Parallel (RNA 2'-OH locked)"
        reasons.append("RNA G4s strongly favor a single parallel conformation due to 2'-OH steric constraints.")
    else:
        if all(lp_len <= 2 for lp_len in loop_lengths) and len(tracts) == 4:
            mono_score = min(1.0, mono_score + 0.10)
            topology = "Parallel (Short-loop locked)"
            reasons.append("Short loops (<=2 nt) strongly favor a single parallel DNA G4 topology.")
        elif mono_score >= 0.7:
            topology = "Likely Single (Parallel/Hybrid)"
        else:
            topology = "Polymorphic (Mixed topologies likely)"

    mono_score = round(max(0.0, min(1.0, mono_score)), 2)
    is_single = mono_score >= 0.70

    if not reasons:
        reasons.append("Canonical 4xG3 motif with well-defined short loops and minimal competing bases.")

    return G4Result(
        sequence=clean_seq,
        na_type=detected_type,
        can_form_g4=True,
        is_single_conformation=is_single,
        g4_score=g4_score,
        monomorphism_score=mono_score,
        predicted_topology=topology,
        g_tracts=tracts,
        loops=loops,
        reasons=reasons,
    )
