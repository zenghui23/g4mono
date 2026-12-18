"""Three-stage machine learning training pipeline for g4mono (11-100 nt).

Stage 1: G4 formation (binary: 0 vs 1)
Stage 2: Conformational monomorphism (binary: 0 vs 1, among G4-forming rows)
Stage 3: G4 topology (multi-class: Parallel / Antiparallel / Hybrid, among labeled G4 rows)
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from g4mono.features import extract_features
from g4mono.heuristic import MAX_SEQ_LEN, TOPOLOGY_CLASSES

CANONICAL_TOPOLOGY_MAP: Dict[str, str] = {
    "parallel": "Parallel",
    "antiparallel": "Antiparallel",
    "anti-parallel": "Antiparallel",
    "anti_parallel": "Antiparallel",
    "hybrid": "Hybrid",
}


def _normalize_topology(value: object) -> Optional[str]:
    """Normalize topology strings into Parallel, Antiparallel, or Hybrid if recognized."""
    if pd.isna(value):
        return None
    key = str(value).strip().lower()
    return CANONICAL_TOPOLOGY_MAP.get(key)


def train_pipeline(
    csv_path: str,
    output_path: str,
    exclude_cation: bool = False,
) -> None:
    """Train a three-stage Random Forest pipeline and export a joblib bundle."""
    df = pd.read_csv(csv_path)
    required_cols = {"sequence", "can_form_g4", "is_single_conformation"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required column(s) in CSV: {sorted(missing_cols)}")

    # Extract biophysical feature matrix (11-100 nt)
    feature_rows = []
    for _, row in df.iterrows():
        na_type = str(row["na_type"]).strip() if pd.notna(row.get("na_type")) else "auto"
        cation = str(row["cation"]).strip() if pd.notna(row.get("cation")) else "Unknown"
        feature_rows.append(extract_features(str(row["sequence"]).strip(), na_type, cation))

    X = pd.DataFrame(feature_rows)
    if exclude_cation:
        X = X.drop(columns=["cation_k", "cation_na"], errors="ignore")
        print("[Info] Excluding cation features (cation_k, cation_na) from training.")

    feature_names: List[str] = list(X.columns)

    # Warn if cation labels look heavily skewed between G4 and non-G4 rows
    if not exclude_cation and "cation" in df.columns:
        cations = df["cation"].fillna("Unknown").astype(str).str.strip()
        pos_cats = set(cations[df["can_form_g4"].astype(int) == 1])
        neg_cats = set(cations[df["can_form_g4"].astype(int) == 0])
        if pos_cats and neg_cats and pos_cats != neg_cats:
            print(
                f"[Warning] Cation distribution differs between G4+ {sorted(pos_cats)} "
                f"and G4- {sorted(neg_cats)}. Consider checking --exclude-cation to test for confounding."
            )

    # Stage 1: Predict G4 formation capability
    y_g4 = df["can_form_g4"].astype(int)
    print(f"[Stage 1 - G4 Formation] Class counts: {y_g4.value_counts().sort_index().to_dict()}")
    if y_g4.nunique() < 2:
        raise ValueError(
            f"Stage 1 requires both classes (0 and 1) in 'can_form_g4', "
            f"but found counts: {y_g4.value_counts().to_dict()}."
        )

    clf_g4 = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
    n_splits_g4 = min(5, int(y_g4.value_counts().min()))
    if n_splits_g4 >= 2:
        cv_g4 = StratifiedKFold(n_splits=n_splits_g4, shuffle=True, random_state=42)
        probs_g4 = cross_val_predict(clf_g4, X, y_g4, cv=cv_g4, method="predict_proba")[:, 1]
        print(f"[Stage 1 - G4 Formation] {n_splits_g4}-Fold ROC-AUC: {roc_auc_score(y_g4, probs_g4):.3f}")
    else:
        print("[Stage 1 - G4 Formation] Skipping CV: minority class has < 2 samples.")
    clf_g4.fit(X, y_g4)

    # Stage 2: Predict single conformation (trained only on G4-forming sequences)
    g4_mask = y_g4 == 1
    X_g4 = X[g4_mask]
    y_mono = df.loc[g4_mask, "is_single_conformation"].astype(int)
    print(f"[Stage 2 - Monomorphism] Class counts: {y_mono.value_counts().sort_index().to_dict()}")

    clf_mono: Optional[RandomForestClassifier] = None
    if y_mono.nunique() >= 2:
        clf_mono = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
        n_splits_mono = min(5, int(y_mono.value_counts().min()))
        if n_splits_mono >= 2:
            cv_mono = StratifiedKFold(n_splits=n_splits_mono, shuffle=True, random_state=42)
            probs_mono = cross_val_predict(clf_mono, X_g4, y_mono, cv=cv_mono, method="predict_proba")[:, 1]
            print(f"[Stage 2 - Monomorphism] {n_splits_mono}-Fold ROC-AUC: {roc_auc_score(y_mono, probs_mono):.3f}")
            print(classification_report(y_mono, (probs_mono >= 0.5).astype(int), zero_division=0))
        else:
            print("[Stage 2 - Monomorphism] Skipping CV: minority class has < 2 samples.")
        clf_mono.fit(X_g4, y_mono)
    else:
        print("[Stage 2 - Monomorphism] Skipping training: requires both classes (0 and 1).")

    # Stage 3: Predict G4 topology (Parallel / Antiparallel / Hybrid)
    clf_topology: Optional[RandomForestClassifier] = None
    present_classes: List[str] = []
    if "topology" in df.columns:
        df_g4 = df.loc[g4_mask].copy()
        df_g4["_norm_topo"] = df_g4["topology"].apply(_normalize_topology)
        valid_topo_mask = df_g4["_norm_topo"].notna()
        X_topo = X.loc[df_g4.index[valid_topo_mask]]
        y_topo = df_g4.loc[valid_topo_mask, "_norm_topo"].astype(str)

        counts = y_topo.value_counts().to_dict()
        present_classes = [cls for cls in TOPOLOGY_CLASSES if cls in counts]
        missing_classes = [cls for cls in TOPOLOGY_CLASSES if cls not in counts]
        print(f"[Stage 3 - Topology] Class counts: {counts}")
        if missing_classes:
            print(f"[Stage 3 - Topology] Missing class(es): {missing_classes}")

        if len(present_classes) >= 2:
            clf_topology = RandomForestClassifier(
                n_estimators=200, random_state=42, class_weight="balanced"
            )
            n_splits_topo = min(5, int(y_topo.value_counts().min()))
            if n_splits_topo >= 2:
                cv_topo = StratifiedKFold(n_splits=n_splits_topo, shuffle=True, random_state=42)
                probs_topo = cross_val_predict(
                    clf_topology, X_topo, y_topo, cv=cv_topo, method="predict_proba"
                )
                classes_sorted = sorted(present_classes)
                preds_topo = [classes_sorted[int(row.argmax())] for row in probs_topo]
                print(
                    f"[Stage 3 - Topology] {n_splits_topo}-Fold Accuracy: "
                    f"{accuracy_score(y_topo, preds_topo):.3f}"
                )
                if len(classes_sorted) == 2:
                    auc = roc_auc_score((y_topo == classes_sorted[1]).astype(int), probs_topo[:, 1])
                    print(f"[Stage 3 - Topology] {n_splits_topo}-Fold ROC-AUC: {auc:.3f}")
                else:
                    auc = roc_auc_score(
                        y_topo, probs_topo, multi_class="ovr", average="macro", labels=classes_sorted
                    )
                    print(f"[Stage 3 - Topology] {n_splits_topo}-Fold Macro ROC-AUC (OvR): {auc:.3f}")
                print(classification_report(y_topo, preds_topo, zero_division=0))
            else:
                print("[Stage 3 - Topology] Skipping CV: minority class has < 2 samples.")
            clf_topology.fit(X_topo, y_topo)
        else:
            print(
                "[Stage 3 - Topology] Skipping classifier fit: need at least 2 distinct "
                "topology classes among Parallel, Antiparallel, and Hybrid."
            )
    else:
        print("[Stage 3 - Topology] No 'topology' column found; skipping Stage 3.")

    # Save trained bundle and metadata
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "version": "0.2.0",
            "clf_g4": clf_g4,
            "clf_mono": clf_mono,
            "clf_topology": clf_topology,
            "topology_classes": present_classes,
            "feature_names": feature_names,
            "include_cation": not exclude_cation,
            "max_seq_len": MAX_SEQ_LEN,
        },
        out_file,
    )
    print(f"Model successfully saved to {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train g4mono three-stage ML classifiers.")
    parser.add_argument(
        "--data",
        default="data/dataset.csv",
        help="Path to labeled CSV dataset (default: data/dataset.csv).",
    )
    parser.add_argument(
        "--output",
        default="models/g4mono_rf.joblib",
        help="Output path for trained model bundle (default: models/g4mono_rf.joblib).",
    )
    parser.add_argument(
        "--exclude-cation",
        action="store_true",
        help="Exclude cation_k and cation_na features to reduce buffer confounding.",
    )
    args = parser.parse_args()
    train_pipeline(args.data, args.output, exclude_cation=args.exclude_cation)
