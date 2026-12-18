"""Basic data-drift indicator: compares live URL feature distribution with training stats."""
import json, os
import numpy as np
from Notebook.fraud_detection_model_ import HybridFraudDetector, MODEL_DIR

STATS_FILE = os.path.join(MODEL_DIR, "feature_stats.json")


def check_drift(urls, z_threshold=0.5, min_samples=50):
    """Mean-shift (in training std units) per feature for a batch of recently seen URLs.
    A feature is flagged when |mean_live - mean_train| / std_train > z_threshold."""
    if len(urls) < min_samples:
        return {"status": "insufficient_data", "n": len(urls), "min_samples": min_samples}
    stats = json.load(open(STATS_FILE))
    det = HybridFraudDetector()
    X = np.array([det._extract_link_features(u) for u in urls])
    mean, std = np.array(stats["mean"]), np.array(stats["std"])
    shift = np.abs(X.mean(0) - mean) / np.where(std == 0, 1, std)
    drifted = {f: round(float(s), 3) for f, s in zip(stats["features"], shift) if s > z_threshold}
    return {"status": "drift" if drifted else "ok", "n": len(urls), "drifted_features": drifted}
