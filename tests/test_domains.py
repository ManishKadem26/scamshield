import pytest

from scamshield import domains as d


@pytest.mark.parametrize(
    "host",
    ["sbi.co.in", "www.onlinesbi.sbi", "retail.sbi.bank.in", "hdfc.bank.in", "netbanking.hdfcbank.com",
     "incometax.gov.in", "paytm.com", "www.amazon.in"],
)  # fmt: skip
def test_official_domains_are_trusted(host):
    assert d.classify_host(host).kind == "official"


@pytest.mark.parametrize(
    ("host", "kind", "brand"),
    [
        ("раytm.com", "homoglyph", "Paytm"),  # Cyrillic р and а
        ("paytrn.com", "homoglyph", "Paytm"),  # rn looks like m
        ("0nlinesbi.com", "homoglyph", "State Bank of India"),
        ("hdfcbamk.com", "typosquat", "HDFC Bank"),
        ("icicbank.com", "typosquat", "ICICI Bank"),
        ("phonpee.in", "typosquat", "PhonePe"),
        ("sbi-kyc-update.xyz", "brand_misuse", "State Bank of India"),
        ("sbikyc.com", "brand_misuse", "State Bank of India"),
        ("sbi.co.in.verify-login.top", "brand_misuse", "State Bank of India"),
        ("paytmkycverify.in", "brand_misuse", "Paytm"),
        ("sbi.bank.in.secure-login.com", "brand_misuse", "State Bank of India"),
    ],
)
def test_lookalikes_are_caught(host, kind, brand):
    v = d.classify_host(host)
    assert (v.kind, v.brand) == (kind, brand)


@pytest.mark.parametrize(
    "host", ["bio.com", "ndtv.com", "wikipedia.org", "irctc.co.in", "bookmyshow.com", "github.com",
             "bank.com", "kitab.in", "studio.com"],
)  # fmt: skip
def test_unrelated_domains_are_not_flagged(host):
    assert d.classify_host(host).kind == "unknown"


def test_punycode_is_decoded_before_comparison():
    host = "раytm".encode("punycode").decode()
    assert d.classify_host(d.host_of(f"https://xn--{host}.com/login")).kind == "homoglyph"


def test_userinfo_trick_uses_the_real_host():
    assert d.host_of("https://sbi.co.in@evil.top/login") == "evil.top"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("visit sbi-kyc.xyz/login now", ["sbi-kyc.xyz/login"]),
        ("go to https://bit.ly/abc.", ["https://bit.ly/abc"]),
        ("bill was not updated.Please call", []),
        ("ok.thanks bro", []),
        ("mail me at a@example.com", []),
        ("pay ravi@okhdfcbank", []),
        ("Rs.500 debited on 12.10.25", []),
    ],
)
def test_extract_urls(text, expected):
    assert d.extract_urls(text) == expected


@pytest.mark.parametrize(
    ("a", "b", "n"),
    [("paytm", "paytm", 0), ("paytm", "patym", 1), ("sbi", "", 3), ("hdfc", "hdcf", 1)],
)
def test_edit_distance(a, b, n):
    assert d.edit_distance(a, b) == d.edit_distance(b, a) == n
