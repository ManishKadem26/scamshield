import csv
from pathlib import Path

import joblib
import pytest

from scamshield.config import Settings
from scamshield.model import build_pipeline, sample_weights

ROOT = Path(__file__).resolve().parents[1]


def rows(name: str) -> list[dict]:
    with (ROOT / "data/processed" / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="session")
def model_path(tmp_path_factory) -> Path:
    train = rows("train.csv")
    y = [int(r["label"]) for r in train]
    w = sample_weights(y, [r["source"] for r in train])
    pipeline = build_pipeline().fit([r["text"] for r in train], y, clf__sample_weight=w)
    path = tmp_path_factory.mktemp("model") / "m.joblib"
    joblib.dump({"pipeline": pipeline, "version": "test"}, path)
    return path


@pytest.fixture
def settings(tmp_path, model_path) -> Settings:
    return Settings(_env_file=None, db_path=tmp_path / "t.db", model_path=model_path, hash_secret="s",
                    telegram_token="1:x", admin_ids="7", rate_limit=5, api_key=None)  # fmt: skip
