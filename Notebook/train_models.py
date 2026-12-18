"""
Train & compare models on the 'Malicious URLs' dataset (malicious_phish.csv: url,type).
benign -> 0 ; phishing/malware/defacement -> 1.

Usage:
    python Notebook/train_models.py --data path/to/malicious_phish.csv

Outputs (Notebook/trained_models/): fraud_detection_model.pkl, fraud_detection_scaler.pkl,
metrics.json, feature_stats.json (training feature mean/std, used for drift checks).
"""
import argparse, json, os, sys, time
from multiprocessing import Pool

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score, confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Notebook.fraud_detection_model_ import HybridFraudDetector, feature_names, MODEL_DIR

_det = HybridFraudDetector()
def _feat(u):
    return _det._extract_link_features(u)


def load_clean(path):
    df = pd.read_csv(path).dropna(subset=["url", "type"])
    conflict = df.groupby("url")["type"].nunique()
    df = df.drop_duplicates("url")
    df = df[~df["url"].isin(conflict[conflict > 1].index)]       # same URL, different labels
    df["label"] = (df["type"] != "benign").astype(int)
    return df.reset_index(drop=True)


def evaluate(name, model, Xte, yte):
    proba = model.predict_proba(Xte)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "model": name,
        "accuracy": accuracy_score(yte, pred),
        "precision": precision_score(yte, pred),
        "recall": recall_score(yte, pred),
        "f1": f1_score(yte, pred),
        "roc_auc": roc_auc_score(yte, proba),
        "confusion_matrix": confusion_matrix(yte, pred).tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--test-size", type=float, default=0.2)
    args = ap.parse_args()

    t0 = time.time()
    df = load_clean(args.data)
    print(f"Clean rows: {len(df):,}  | fraud share: {df.label.mean():.3f}")
    print(df["type"].value_counts().to_string())

    with Pool() as pool:
        X = np.array(pool.map(_feat, df["url"].tolist(), chunksize=5000), dtype=np.float32)
    y = df["label"].values
    print(f"Features: {X.shape}  ({time.time()-t0:.0f}s)")

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=args.test_size, random_state=42, stratify=y)
    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)

    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(n_estimators=100, max_depth=20, min_samples_leaf=10,
                                               class_weight="balanced", n_jobs=-1, random_state=42),
        "XGBoost": XGBClassifier(n_estimators=400, max_depth=8, learning_rate=0.1, subsample=0.8,
                                 colsample_bytree=0.8, n_jobs=-1, random_state=42, eval_metric="logloss",
                                 scale_pos_weight=float((ytr == 0).sum() / (ytr == 1).sum())),
    }
    results, fitted = [], {}
    for name, m in models.items():
        t1 = time.time(); m.fit(Xtr_s, ytr)
        r = evaluate(name, m, Xte_s, yte); r["train_seconds"] = round(time.time() - t1, 1)
        results.append(r); fitted[name] = m
        print(f"{name:20s} acc={r['accuracy']:.4f} prec={r['precision']:.4f} rec={r['recall']:.4f} "
              f"f1={r['f1']:.4f} auc={r['roc_auc']:.4f} ({r['train_seconds']}s)")

    best = max(results, key=lambda r: r["f1"])["model"]
    print("Best model (by F1):", best)

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(fitted[best], os.path.join(MODEL_DIR, "fraud_detection_model.pkl"), compress=3)
    joblib.dump(scaler, os.path.join(MODEL_DIR, "fraud_detection_scaler.pkl"))

    imp = getattr(fitted[best], "feature_importances_", None)
    summary = {
        "dataset": os.path.basename(args.data), "rows_after_cleaning": int(len(df)),
        "train_rows": int(len(ytr)), "test_rows": int(len(yte)),
        "label_mapping": "benign=0; phishing/malware/defacement=1",
        "best_model": best, "results": results,
        "feature_importance": dict(zip(feature_names, map(float, imp))) if imp is not None else None,
    }
    json.dump(summary, open(os.path.join(MODEL_DIR, "metrics.json"), "w"), indent=2)
    json.dump({"features": feature_names, "mean": Xtr.mean(0).tolist(), "std": Xtr.std(0).tolist(),
               "fraud_rate": float(ytr.mean())},
              open(os.path.join(MODEL_DIR, "feature_stats.json"), "w"), indent=2)
    # small sample for the repo
    df.sample(5000, random_state=42)[["url", "label"]].to_csv(
        os.path.join(os.path.dirname(__file__), "sample_urls.csv"), index=False)
    print(f"Done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
