import httpx
import pytest

from scamshield.checker import Checker
from scamshield.ratelimit import RateLimiter
from scamshield.rules import Hit
from scamshield.safebrowsing import SafeBrowsing
from scamshield.scoring import LIKELY_SCAM_AT, Verdict, combine, verdict
from scamshield.storage import Storage


def test_model_alone_cannot_say_likely_scam():
    assert verdict(combine([], 1.0)) is Verdict.SUSPICIOUS


def test_decisive_rule_cannot_be_voted_down_by_the_model():
    assert combine([Hit("lookalike_domain", 0.85, "")], 0.0) >= LIKELY_SCAM_AT


def test_rules_only_mode_without_a_model(settings, tmp_path):
    c = Checker(settings.model_copy(update={"model_path": tmp_path / "missing"}))
    r = c.check("Enter UPI PIN to receive Rs 5000")
    assert (r.verdict, r.model_version) == (Verdict.LIKELY_SCAM, "rules-only")


def test_rate_limiter_window_and_key_bound():
    now = [0.0]
    rl = RateLimiter(2, 10, clock=lambda: now[0], max_keys=3)
    assert [rl.allow("a") for _ in range(3)] == [True, True, False]
    now[0] = 10.0
    assert rl.allow("a")
    for k in range(50):
        rl.allow(k)
    assert len(rl._seen) == 3


def test_hash_depends_on_the_secret(tmp_path):
    a, b = Storage(tmp_path / "a.db", b"1"), Storage(tmp_path / "b.db", b"2")
    assert a.hash("user:1") != b.hash("user:1")


async def test_safe_browsing_match_and_failure(settings):
    seen = {}

    def handler(request):
        seen["key"], seen["url"] = request.headers["X-Goog-Api-Key"], str(request.url)
        return httpx.Response(
            200, json={"threats": [{"url": "http://a.example/", "threatTypes": ["MALWARE"]}]}
        )

    c = Checker(settings)
    c.lookup = SafeBrowsing("secret", httpx.MockTransport(handler))
    assert (await c.check_async("see http://a.example/")).verdict is Verdict.LIKELY_SCAM
    assert seen["key"] == "secret" and "secret" not in seen["url"]

    c.lookup = SafeBrowsing("k", httpx.MockTransport(lambda r: httpx.Response(500)))
    assert (await c.check_async("lunch? http://a.example/")).verdict is not Verdict.LIKELY_SCAM


def test_safe_browsing_is_off_by_default(settings):
    assert Checker(settings).lookup is None


@pytest.mark.parametrize(
    "text",
    [
        "This is CBI officer, you are under digital arrest, stay on video call",
        "Mom I lost my phone, this is my new number, send money urgently",
        "Join our stock trading WhatsApp group, guaranteed returns of 40% monthly",
        "Work from home, earn Rs 5000 daily, message on WhatsApp",
    ],
)
def test_scam_types_missing_from_training_data_are_not_called_safe(text, settings):
    assert Checker(settings).check(text).verdict is not Verdict.SAFE
