"""Two-stage machine learning training template for g4mono."""

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from g4mono.features import extract_features


def train_pipeline(csv_path: str, output_path: str) -> None:
    """Train a two-stage Random Forest pipeline (G4 formation -> monomorphism)."""
    df = pd.read_csv(csv_path)

    # Extract biophysical feature matrix for all valid 11-50 nt sequences
    feature_rows = [
        extract_features(row["sequence"], row["na_type"], row.get("cation", "K+"))
        for _, row in df.iterrows()
    ]
    X = pd.DataFrame(feature_rows)

    # Stage 1: Predict G4 formation capability
    y_g4 = df["can_form_g4"].astype(int)
    clf_g4 = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")

    n_splits = min(5, int(y_g4.value_counts().min()))
    if n_splits >= 2:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        probs_g4 = cross_val_predict(clf_g4, X, y_g4, cv=cv, method="predict_proba")[:, 1]
        print(f"[Stage 1 - G4 Formation] {n_splits}-Fold ROC-AUC: {roc_auc_score(y_g4, probs_g4):.3f}")
    clf_g4.fit(X, y_g4)

    # Stage 2: Predict single conformation (trained only on G4-forming sequences)
    g4_mask = y_g4 == 1
    X_mono = X[g4_mask]
    y_mono = df.loc[g4_mask, "is_single_conformation"].astype(int)

    clf_mono = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
    n_splits_mono = min(5, int(y_mono.value_counts().min()))
    if n_splits_mono >= 2:
        cv_mono = StratifiedKFold(n_splits=n_splits_mono, shuffle=True, random_state=42)
        probs_mono = cross_val_predict(clf_mono, X_mono, y_mono, cv=cv_mono, method="predict_proba")[:, 1]
        print(f"[Stage 2 - Monomorphism] {n_splits_mono}-Fold ROC-AUC: {roc_auc_score(y_mono, probs_mono):.3f}")
        print(classification_report(y_mono, (probs_mono >= 0.5).astype(int)))
    clf_mono.fit(X_mono, y_mono)

    # Save trained classifiers and feature schema
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"clf_g4": clf_g4, "clf_mono": clf_mono, "feature_names": list(X.columns)},
        out_file,
    )
    print(f"Model successfully saved to {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train g4mono two-stage ML classifiers.")
    parser.add_argument("--data", default="data/sample_dataset.csv", help="Path to labeled CSV dataset.")
    parser.add_argument("--output", default="models/g4mono_rf.joblib", help="Output path for trained model.")
    args = parser.parse_args()
    train_pipeline(args.data, args.output)
