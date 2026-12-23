"""Train the baseline on data/processed/train.csv and save models/baseline.joblib."""

import csv
import hashlib
from pathlib import Path

import joblib

from scamshield.model import build_pipeline, sample_weights

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data/processed/train.csv"
MODEL = ROOT / "models/baseline.joblib"


def main() -> None:
    with TRAIN.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    labels = [int(r["label"]) for r in rows]
    weights = sample_weights(labels, [r["source"] for r in rows])
    pipeline = build_pipeline().fit([r["text"] for r in rows], labels, clf__sample_weight=weights)
    version = "tfidf-lr-" + hashlib.sha256(TRAIN.read_bytes()).hexdigest()[:8]
    MODEL.parent.mkdir(exist_ok=True)
    joblib.dump({"pipeline": pipeline, "version": version}, MODEL, compress=3)
    print(f"trained {version} on {len(rows)} messages, {MODEL.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
