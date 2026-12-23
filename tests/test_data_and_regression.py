"""Data integrity, plus a regression set of real reported scams.

tests/known_scams.csv holds TRAINING messages, so passing here says nothing about
generalisation. It only guarantees that scams we once caught stay caught.
"""

import csv
from pathlib import Path

import pytest

from scamshield.checker import Checker
from scamshield.scoring import Verdict

from conftest import rows

with (Path(__file__).parent / "known_scams.csv").open(encoding="utf-8", newline="") as f:
    KNOWN = list(csv.DictReader(f))


def test_no_message_or_template_is_in_both_train_and_test():
    train, test = rows("train.csv"), rows("test.csv")
    for field in ("id", "group"):
        assert not {r[field] for r in train} & {r[field] for r in test}


def test_probe_set_is_never_trained_on():
    train = {r["text"] for r in rows("train.csv")}
    probe = rows("probe_genuine_bank.csv")
    assert probe and not train & {r["text"] for r in probe}


def test_regression_messages_come_from_train_only():
    train = {r["id"] for r in rows("train.csv")}
    assert {r["id"] for r in KNOWN} <= train


@pytest.mark.parametrize("row", KNOWN, ids=[r["id"] for r in KNOWN])
def test_known_scam_is_still_flagged(row, settings):
    assert Checker(settings).check(row["text"]).verdict is not Verdict.SAFE


@pytest.mark.parametrize(
    "text",
    ["Bhai kal exam kitne baje hai?", "Beta khana kha liya? Call karna", "मैं घर पहुंच गया हूं",
     "Your OTP is 482913. Do not share it with anyone.", "Meeting moved to 4 pm, see you there"],
)  # fmt: skip
def test_everyday_messages_are_not_called_likely_scam(text, settings):
    assert Checker(settings).check(text).verdict is not Verdict.LIKELY_SCAM
