"""Biophysical heuristic baseline for DNA/RNA G-quadruplex analysis (11-100 nt)."""

from dataclasses import dataclass, field
import math
import re
from typing import Dict, List, Literal, Tuple

NucleicAcidType = Literal["DNA", "RNA"]

MIN_SEQ_LEN = 11
MAX_SEQ_LEN = 100
DEFAULT_WINDOW_LEN = 25
TOPOLOGY_CLASSES: Tuple[str, ...] = ("Parallel", "Antiparallel", "Hybrid")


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
    topology_probabilities: Dict[str, float] = field(default_factory=dict)
    g_tracts: List[str] = field(default_factory=list)
    loops: List[str] = field(default_factory=list)
    backend: str = "heuristic"
    reasons: List[str] = field(default_factory=list)


def detect_na_type(seq: str, na_type: str = "auto") -> NucleicAcidType:
    """Detect whether the input sequence is DNA or RNA."""
    seq_upper = re.sub(r"\s+", "", str(seq).upper())
    normalized = str(na_type).upper().strip()
    if normalized in ("DNA", "RNA"):
        return normalized  # type: ignore[return-value]
    if "U" in seq_upper and "T" in seq_upper:
        raise ValueError("Sequence contains both 'T' and 'U'. Please specify DNA or RNA explicitly.")
    return "RNA" if "U" in seq_upper else "DNA"


def validate_sequence(seq: str, na_type: NucleicAcidType) -> str:
    """Normalize whitespace/case and enforce valid bases and 11-100 nt length bounds."""
    clean_seq = re.sub(r"\s+", "", str(seq).upper())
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


def _g4hunter_base_scores(seq: str) -> List[int]:
    """Assign per-nucleotide G4Hunter-inspired scores (+1..+4 for G-runs, -1..-4 for C-runs)."""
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
            val = min(run_len, 4) * (1 if ch == "G" else -1)
            scores.extend([val] * run_len)
            i = j
        else:
            scores.append(0)
            i += 1
    return scores


def calculate_g4hunter_score(seq: str) -> float:
    """Calculate the global G4Hunter-inspired propensity score for a sequence."""
    scores = _g4hunter_base_scores(seq)
    return round(sum(scores) / len(scores), 3) if scores else 0.0


def calculate_max_window_g4hunter_score(seq: str, window_len: int = DEFAULT_WINDOW_LEN) -> float:
    """Calculate the maximum sliding-window G4Hunter score (useful for sequences > 25 nt)."""
    scores = _g4hunter_base_scores(seq)
    n = len(scores)
    if n == 0:
        return 0.0
    if n <= window_len:
        return round(sum(scores) / n, 3)

    window_sum = sum(scores[:window_len])
    max_sum = window_sum
    for idx in range(window_len, n):
        window_sum += scores[idx] - scores[idx - window_len]
        if window_sum > max_sum:
            max_sum = window_sum
    return round(max_sum / window_len, 3)


def extract_tracts_and_loops(seq: str, min_g: int = 3) -> Tuple[List[str], List[str]]:
    """Extract consecutive G-tracts (length >= min_g) and intervening loop sequences."""
    matches = list(re.finditer(rf"G{{{min_g},}}", seq))
    tracts = [m.group(0) for m in matches]
    loops = [seq[matches[i].end() : matches[i + 1].start()] for i in range(len(matches) - 1)]
    return tracts, loops


def _select_best_core_window(
    tracts: List[str], loops: List[str]
) -> Tuple[List[str], List[str], int]:
    """Select the most compact 4-tract core motif (4 G-tracts + 3 loops) if >= 4 tracts exist."""
    if len(tracts) < 4:
        return tracts, loops, 0
    best_idx = 0
    best_span = float("inf")
    for i in range(len(tracts) - 3):
        span = sum(len(t) for t in tracts[i : i + 4]) + sum(len(lp) for lp in loops[i : i + 3])
        if span < best_span:
            best_span = span
            best_idx = i
    return tracts[best_idx : best_idx + 4], loops[best_idx : best_idx + 3], best_idx


def _softmax(logits: Dict[str, float]) -> Dict[str, float]:
    """Convert raw topology logits into normalized probabilities summing to 1.0."""
    max_val = max(logits.values())
    exps = {k: math.exp(v - max_val) for k, v in logits.items()}
    total = sum(exps.values())
    probs = {k: round(v / total, 3) for k, v in exps.items()}
    # Adjust rounding residual on the highest-probability class so sum == 1.0
    top_key = max(probs, key=lambda k: probs[k])
    diff = round(1.0 - sum(probs.values()), 3)
    probs[top_key] = round(probs[top_key] + diff, 3)
    return probs


def predict_topology_heuristic(
    na_type: NucleicAcidType,
    core_tracts: List[str],
    core_loops: List[str],
    cation: str = "K+",
) -> Tuple[str, Dict[str, float], List[str]]:
    """
    Estimate G4 conformation probabilities across Parallel, Antiparallel, and Hybrid.

    Returns:
        Tuple of (predicted_topology, topology_probabilities, topology_notes).
    """
    logits: Dict[str, float] = {"Parallel": 0.0, "Antiparallel": 0.0, "Hybrid": 0.0}
    notes: List[str] = []
    cation_norm = str(cation).upper().strip() if cation is not None else "UNKNOWN"

    loop_lens = [len(lp) for lp in core_loops] if core_loops else [0]
    min_lp = min(loop_lens)
    max_lp = max(loop_lens)
    mean_lp = sum(loop_lens) / len(loop_lens)
    total_lp = sum(loop_lens)

    # Rule 1: RNA 2'-OH steric constraint locks ribose into anti, strongly favoring Parallel
    if na_type == "RNA":
        logits["Parallel"] += 3.2
        logits["Antiparallel"] -= 1.0
        logits["Hybrid"] -= 0.5
        notes.append("RNA 2'-OH steric constraints strongly favor a Parallel topology.")
    else:
        # Rule 2: Loop length profile in DNA strongly shapes propeller vs. lateral/diagonal loops
        if all(lp_len <= 2 for lp_len in loop_lens) or total_lp <= 4:
            logits["Parallel"] += 2.3
            logits["Antiparallel"] -= 0.8
            logits["Hybrid"] -= 0.3
            notes.append(f"Short DNA loops ({loop_lens} nt) favor propeller turns and a Parallel topology.")
        elif min_lp == 1 and loop_lens.count(1) >= 2:
            logits["Parallel"] += 1.6
            logits["Hybrid"] += 0.4
            logits["Antiparallel"] -= 0.5
            notes.append(f"Multiple 1-nt loops ({loop_lens} nt) favor a Parallel or Hybrid fold.")
        elif min_lp == 1:
            logits["Hybrid"] += 0.9
            logits["Parallel"] += 0.6
            notes.append(f"Mixed DNA loops ({loop_lens} nt) with a single 1-nt loop allow Parallel/Hybrid folding.")
        elif mean_lp >= 2.5 and max_lp <= 4:
            # Classic human telomere-like loop regime (e.g., TTA [3, 3, 3])
            if cation_norm == "NA+":
                logits["Antiparallel"] += 1.5
                logits["Hybrid"] -= 0.1
                notes.append(f"Medium DNA loops ({loop_lens} nt) in Na+ favor an Antiparallel basket topology.")
            else:
                logits["Hybrid"] += 1.6
                logits["Antiparallel"] += 0.2
                notes.append(f"Medium DNA loops ({loop_lens} nt) in {cation_norm or 'non-Na+'} favor a Hybrid (3+1) topology.")
        elif max_lp >= 4 and min_lp >= 2:
            logits["Antiparallel"] += 1.4
            logits["Hybrid"] += 0.5
            logits["Parallel"] -= 0.7
            notes.append(f"Longer DNA loops ({loop_lens} nt) promote lateral/diagonal turns (Antiparallel).")

        # Asymmetric loops (excluding very short Parallel-locked cases) promote Hybrid folding
        if max_lp - min_lp >= 2 and min_lp >= 2:
            logits["Hybrid"] += 0.7
            notes.append(f"Asymmetric loop lengths ({loop_lens} nt) increase Hybrid topology propensity.")

        # Four-tetrad long-loop DNA motifs (e.g., G4T4G4...) tend to form Antiparallel structures
        if core_tracts and all(len(t) >= 4 for t in core_tracts) and min_lp >= 3:
            logits["Antiparallel"] += 0.5
            notes.append("4-tetrad G-runs with >=3-nt loops support Antiparallel folding.")

        # T-rich lateral/diagonal loops modestly favor Antiparallel / Hybrid in DNA
        all_loop_seq = "".join(core_loops)
        if all_loop_seq and min_lp >= 2 and (all_loop_seq.count("T") / len(all_loop_seq)) >= 0.5:
            logits["Antiparallel"] += 0.3
            logits["Hybrid"] += 0.3

    # Rule 3: Cation effect (Na+ stabilizes Antiparallel DNA; K+ supports Parallel/Hybrid)
    if cation_norm == "NA+":
        if na_type == "DNA":
            logits["Antiparallel"] += 1.4
            logits["Parallel"] -= 0.4
            logits["Hybrid"] -= 0.2
            notes.append("Na+ ions generally stabilize Antiparallel DNA G4 topologies.")
        else:
            logits["Antiparallel"] += 0.2
    elif cation_norm == "K+":
        if na_type == "DNA":
            logits["Hybrid"] += 0.4
            logits["Parallel"] += 0.3

    probs = _softmax(logits)
    predicted_topology = max(probs, key=lambda k: probs[k])
    return predicted_topology, probs, notes


def analyze_heuristic(
    sequence: str,
    na_type: str = "auto",
    cation: str = "K+",
) -> G4Result:
    """Evaluate G4 formation, single-conformation likelihood, and topology using biophysical rules."""
    detected_type = detect_na_type(sequence, na_type)
    clean_seq = validate_sequence(sequence, detected_type)

    g4_score = calculate_g4hunter_score(clean_seq)
    max_win_score = calculate_max_window_g4hunter_score(clean_seq, DEFAULT_WINDOW_LEN)
    tracts, loops = extract_tracts_and_loops(clean_seq, min_g=3)
    core_tracts, core_loops, _ = _select_best_core_window(tracts, loops)
    reasons: List[str] = []

    # Step 1: Assess intramolecular G4 formation capability (supports flanking sequences up to 100 nt)
    has_canonical_window = (
        len(core_tracts) == 4
        and len(core_loops) == 3
        and all(1 <= len(lp) <= 12 for lp in core_loops)
    )
    can_form_g4 = (
        (len(tracts) >= 4 and g4_score >= 1.2)
        or (has_canonical_window and g4_score >= 1.0)
        or (has_canonical_window and max_win_score >= 1.2 and g4_score >= 0.2)
    )

    if not can_form_g4:
        reasons.append(
            f"Low G4 propensity (global score={g4_score}, max 25-nt window score={max_win_score}, "
            f"G3+ tracts={len(tracts)})."
        )
        return G4Result(
            sequence=clean_seq,
            na_type=detected_type,
            can_form_g4=False,
            is_single_conformation=False,
            g4_score=g4_score,
            monomorphism_score=0.0,
            predicted_topology="Non-G4",
            topology_probabilities={cls: 0.0 for cls in TOPOLOGY_CLASSES},
            g_tracts=tracts,
            loops=loops,
            backend="heuristic",
            reasons=reasons,
        )

    # Step 2: Assess single-conformation (monomorphism) likelihood
    mono_score = 1.0

    # Factor A: Number of G-tracts (exact 4 minimizes alternative / spare-tire registers)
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

    # Factor D: Competing cytosines (Watson-Crick hairpin/duplex competition)
    c_ratio = clean_seq.count("C") / len(clean_seq)
    if c_ratio > 0.2:
        mono_score -= 0.20
        reasons.append(f"High cytosine content ({c_ratio:.0%}): potential competing duplex/hairpin structures.")

    # Factor E: Longer sequences (> 50 nt) carry flanking interference / tandem G4 risks
    if len(clean_seq) > 50:
        mono_score -= 0.15
        reasons.append(
            f"Extended sequence length ({len(clean_seq)} nt > 50 nt): flanking regions may cause "
            "competing folds or alternative conformations."
        )

    # Factor F: Structural rigidity bonuses for RNA and short-loop DNA
    if detected_type == "RNA":
        mono_score = min(1.0, mono_score + 0.15)
    elif all(lp_len <= 2 for lp_len in [len(lp) for lp in core_loops]) and len(tracts) == 4:
        mono_score = min(1.0, mono_score + 0.10)

    mono_score = round(max(0.0, min(1.0, mono_score)), 2)
    is_single = mono_score >= 0.70

    # Step 3: Predict G4 conformation (Parallel, Antiparallel, or Hybrid)
    predicted_topology, topo_probs, topo_notes = predict_topology_heuristic(
        na_type=detected_type,
        core_tracts=core_tracts,
        core_loops=core_loops,
        cation=cation,
    )
    reasons.extend(topo_notes)

    if not is_single:
        reasons.append(
            f"Predicted polymorphic mixture (dominant topology tendency: {predicted_topology})."
        )

    return G4Result(
        sequence=clean_seq,
        na_type=detected_type,
        can_form_g4=True,
        is_single_conformation=is_single,
        g4_score=g4_score,
        monomorphism_score=mono_score,
        predicted_topology=predicted_topology,
        topology_probabilities=topo_probs,
        g_tracts=tracts,
        loops=loops,
        backend="heuristic",
        reasons=reasons,
    )
