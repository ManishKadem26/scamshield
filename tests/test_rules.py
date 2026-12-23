import pytest

from scamshield import rules
from scamshield.text import ml_text, normalise, redact


def names(text):
    return {h.rule for h in rules.check(text)}


@pytest.mark.parametrize(
    ("text", "rule"),
    [
        ("Enter your UPI PIN to receive Rs 5000 cashback", "pin_to_receive"),
        ("Paise lene ke liye PIN daalein, payment turant aayega", "pin_to_receive"),
        ("Please share the OTP you got", "secret_request"),
        ("Sir OTP bata dijiye jaldi", "secret_request"),
        ("कृपया अपना ओटीपी बताएं", "secret_request"),
        ("Dear customer your SBI account will be blocked today", "account_threat"),
        ("Aapka khata band ho jayega, KYC update kare", "kyc_update"),
        ("आपका खाता बंद हो जाएगा", "account_threat"),
        ("आपकी बिजली आज रात काट दी जाएगी", "power_threat"),
        ("Your electri city power will be disconnected tonight", "power_threat"),
        ("Congratulations you won 25 lakh in KBC lottery", "prize"),
        ("आपको इनाम में 5 लाख मिले हैं", "prize"),
        ("Work from home, earn Rs 5000 daily on WhatsApp", "job_offer"),
        ("Install AnyDesk so our executive can help", "remote_app"),
        ("Your eK.Y.C has expired", "obfuscation"),
        ("A parcel in your name has drugs, you are under digital arrest", "digital_arrest"),
        ("Pay now or we take legal action", "legal_threat"),
        ("Guaranteed returns of 40% every month", "investment"),
        ("Pay registration fee of Rs 999 to confirm", "upfront_fee"),
        ("Update KYC at http://sbi-verify.xyz", "lure_with_link"),
        ("Login at http://103.21.4.9/sbi", "ip_link"),
        ("see https://bit.ly/3xyz", "short_link"),
    ],
)
def test_rule_fires(text, rule):
    assert rule in names(text)


@pytest.mark.parametrize(
    "text",
    [
        "123456 is your OTP. Do not share it with anyone, SBI never asks for it.",
        "OTP kisi ko mat batao beta",
        "अपना ओटीपी किसी को न बताएं",
    ],
)
def test_never_share_warnings_are_not_secret_requests(text):
    assert "secret_request" not in names(text)


@pytest.mark.parametrize(
    "text",
    ["Hi, are we meeting at 5 today?", "Mummy I reached the hostel, will call at night",
     "Class cancelled tomorrow, sir ne bola", "Happy birthday bro! party kab de raha hai"],
)  # fmt: skip
def test_ordinary_chat_has_no_hits(text):
    assert rules.check(text) == []


def test_official_link_is_not_flagged():
    assert not {"lookalike_domain", "brand_misuse"} & names("Login at https://sbi.bank.in to view")


def test_score_is_bounded_and_monotonic():
    a, b = rules.Hit("a", 0.5, ""), rules.Hit("b", 0.5, "")
    assert rules.score([]) == 0
    assert rules.score([a]) == 0.5 < rules.score([a, b]) < 1


def test_zero_width_characters_are_removed():
    assert normalise("O\u200bT\u200bP") == "OTP"


def test_dataset_masks_do_not_leak_into_model_text():
    # The same message, masked by the dataset or typed by a user, must look the same to the model.
    assert ml_text("Click <URL> or call <PHONE_NUMBER>") == ml_text(
        "Click http://a.example/x or call 9876543210"
    )
    assert "<" not in ml_text("<NAMED_ENTITY> your <URL>")


def test_redact_removes_identifiers_but_keeps_the_domain():
    out = redact(
        "Pay ravi@okaxis or call 98765 43210, a@b.com, http://sbi-kyc.xyz/u?id=77 a/c 123456"
    )
    for secret in ("ravi", "98765", "a@b.com", "id=77", "123456"):
        assert secret not in out
    assert "sbi-kyc.xyz" in out


@pytest.mark.parametrize("text", ["a" * 4000, "1 " * 2000, "a." * 2000, "pin " * 1000, "@" * 4000])
def test_no_pathological_regex(text):
    import time

    start = time.perf_counter()
    rules.check(text)
    ml_text(text)
    redact(text)
    assert time.perf_counter() - start < 1.0
