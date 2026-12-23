"""One entry point, used by both the API and the bot, so they can never disagree."""

import logging
from dataclasses import dataclass

from . import domains, rules, scoring
from .config import Settings
from .model import Classifier
from .rules import Hit
from .safebrowsing import SafeBrowsing
from .scoring import Verdict

log = logging.getLogger(__name__)
MAX_REASONS = 4


@dataclass(frozen=True)
class Result:
    verdict: Verdict
    score: float
    hits: tuple[Hit, ...]
    reasons: tuple[str, ...]
    model_version: str


class Checker:
    def __init__(self, settings: Settings):
        self.model = Classifier(settings.model_path)
        key = settings.safe_browsing_key
        self.lookup = (
            SafeBrowsing(key.get_secret_value())
            if settings.safe_browsing_enabled and key and key.get_secret_value()
            else None
        )

    def check(self, text: str, flagged_urls: tuple[str, ...] = ()) -> Result:
        hits = rules.check(text)
        score = scoring.combine(hits, self.model.predict(text))
        if flagged_urls:
            hits.insert(
                0, Hit("safe_browsing", 0.95, "Google Safe Browsing lists this link as dangerous.")
            )
            score = max(score, 0.95)
        verdict = scoring.verdict(score)
        reasons = [h.reason for h in hits[:MAX_REASONS]]
        if verdict is not Verdict.SAFE and not reasons:
            reasons = [
                "The wording is similar to known scam messages, but no specific sign was found."
            ]
        return Result(verdict, score, tuple(hits), tuple(reasons), self.model.version)

    async def check_async(self, text: str) -> Result:
        """Adds the optional network lookup. If that fails, the local result still stands."""
        flagged: tuple[str, ...] = ()
        if self.lookup and (urls := domains.extract_urls(text)):
            flagged = await self.lookup.flagged(urls)
        return self.check(text, flagged)
