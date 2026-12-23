"""Combine rules and ML into one score and a three-level verdict.

score = RULE_WEIGHT * rules + (1 - RULE_WEIGHT) * ml, then two adjustments:

* Floors. "Decisive" rules (a lookalike domain, "enter PIN to receive money") set a minimum
  score equal to their weight. The training data masks real links and predates some scams, so
  the model cannot judge these and must not be able to vote them down.
* Cap. Without any rule hit the score stays below LIKELY_SCAM, so the strongest verdict
  always comes with a reason the user can check.

The blend, the weight and both thresholds were chosen on out-of-fold TRAINING predictions
(python scripts/evaluate.py --tune). A noisy-OR combination was tried first and lost.
"""

from collections.abc import Sequence
from enum import StrEnum

from .rules import Hit
from .rules import score as rule_score

RULE_WEIGHT = 0.3
SUSPICIOUS_AT = 0.45
LIKELY_SCAM_AT = 0.65

DECISIVE = frozenset(
    # Evidence the training data hides or lacks
    "pin_to_receive secret_request lookalike_domain brand_misuse remote_app ip_link "
    # Scam types that barely appear in the training data, so the model cannot judge them
    "digital_arrest investment tower_rent relative_emergency job_offer".split()
)
STRONG_RULES = 0.7  # several rules agreeing is at least SUSPICIOUS, whatever the model says


class Verdict(StrEnum):
    SAFE = "SAFE"
    SUSPICIOUS = "SUSPICIOUS"
    LIKELY_SCAM = "LIKELY_SCAM"


def combine(hits: Sequence[Hit], ml_prob: float | None) -> float:
    rules = rule_score(hits)
    if ml_prob is None:
        return rules
    s = RULE_WEIGHT * rules + (1 - RULE_WEIGHT) * ml_prob
    s = max([s, *(h.weight for h in hits if h.rule in DECISIVE)])
    if rules >= STRONG_RULES:
        s = max(s, SUSPICIOUS_AT)
    if not hits:
        s = min(s, LIKELY_SCAM_AT - 0.01)
    return s


def verdict(score: float) -> Verdict:
    if score >= LIKELY_SCAM_AT:
        return Verdict.LIKELY_SCAM
    if score >= SUSPICIOUS_AT:
        return Verdict.SUSPICIOUS
    return Verdict.SAFE
