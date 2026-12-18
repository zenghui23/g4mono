"""Machine learning inference backend for trained g4mono three-stage models."""

from pathlib import Path
from typing import Dict

from .features import extract_features
from .heuristic import (
    G4Result,
    TOPOLOGY_CLASSES,
    calculate_g4hunter_score,
    detect_na_type,
    extract_tracts_and_loops,
    validate_sequence,
)


def predict_with_ml(
    sequence: str,
    model_path: str,
    na_type: str = "auto",
    cation: str = "K+",
) -> G4Result:
    """
    Run inference with a trained joblib model bundle created by scripts/train.py.

    Lazily imports optional ML dependencies (joblib, pandas) so heuristic mode
    remains completely zero-dependency.
    """
    try:
        import joblib
        import pandas as pd
    except ImportError as exc:
        raise ImportError(
            "ML inference requires optional dependencies. Install with: pip install -e '.[ml]'"
        ) from exc

    model_file = Path(model_path)
    if not model_file.exists():
        raise FileNotFoundError(f"Model file not found: {model_file}")

    bundle = joblib.load(model_file)
    clf_g4 = bundle["clf_g4"]
    clf_mono = bundle.get("clf_mono")
    clf_topology = bundle.get("clf_topology")
    feature_names = bundle["feature_names"]
    trained_topo_classes = list(bundle.get("topology_classes", []))

    detected_type = detect_na_type(sequence, na_type)
    clean_seq = validate_sequence(sequence, detected_type)
    g4_score = calculate_g4hunter_score(clean_seq)
    tracts, loops = extract_tracts_and_loops(clean_seq, min_g=3)

    feats = extract_features(clean_seq, na_type=detected_type, cation=cation)
    X = pd.DataFrame([[feats[name] for name in feature_names]], columns=feature_names)

    # Stage 1: G4 formation prediction
    g4_probs = clf_g4.predict_proba(X)[0]
    g4_classes = list(clf_g4.classes_)
    p_g4 = float(g4_probs[g4_classes.index(1)]) if 1 in g4_classes else 0.0
    can_form_g4 = p_g4 >= 0.5

    reasons = [f"ML Stage 1 probability of G4 formation: {p_g4:.3f}."]

    if not can_form_g4:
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
            backend="ml",
            reasons=reasons,
        )

    # Stage 2: Monomorphism prediction
    if clf_mono is not None:
        mono_probs = clf_mono.predict_proba(X)[0]
        mono_classes = list(clf_mono.classes_)
        p_mono = float(mono_probs[mono_classes.index(1)]) if 1 in mono_classes else 0.0
        is_single = p_mono >= 0.5
        reasons.append(f"ML Stage 2 probability of single conformation: {p_mono:.3f}.")
    else:
        p_mono = 0.0
        is_single = False
        reasons.append("ML Stage 2 classifier was not trained (missing binary labels).")

    # Stage 3: Topology prediction across Parallel / Antiparallel / Hybrid
    topo_probs: Dict[str, float] = {cls: 0.0 for cls in TOPOLOGY_CLASSES}
    if clf_topology is not None:
        raw_probs = clf_topology.predict_proba(X)[0]
        for cls_name, prob in zip(clf_topology.classes_, raw_probs):
            topo_probs[str(cls_name)] = round(float(prob), 3)
        predicted_topology = max(topo_probs, key=lambda k: topo_probs[k])
        missing_classes = [c for c in TOPOLOGY_CLASSES if c not in list(clf_topology.classes_)]
        if missing_classes:
            reasons.append(
                f"Note: Stage 3 model was not trained on missing class(es): {missing_classes}."
            )
    elif trained_topo_classes:
        only_cls = trained_topo_classes[0]
        topo_probs[only_cls] = 1.0
        predicted_topology = only_cls
        reasons.append(
            f"Note: Stage 3 model saw only '{only_cls}' during training; add Antiparallel/Hybrid data."
        )
    else:
        predicted_topology = "Unknown"
        reasons.append("Stage 3 topology classifier unavailable in model bundle.")

    return G4Result(
        sequence=clean_seq,
        na_type=detected_type,
        can_form_g4=True,
        is_single_conformation=is_single,
        g4_score=g4_score,
        monomorphism_score=round(p_mono, 3),
        predicted_topology=predicted_topology,
        topology_probabilities=topo_probs,
        g_tracts=tracts,
        loops=loops,
        backend="ml",
        reasons=reasons,
    )
