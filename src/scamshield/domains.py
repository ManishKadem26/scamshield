"""Link extraction and lookalike-domain detection.

Checks run from most to least certain, and the first hit wins:
1. official    exact registered domain on the allowlist, or a reserved zone
2. homoglyph   identical to an official name once lookalike characters are folded
3. typosquat   small edit distance from an official name
4. brand_misuse the brand name appears in a domain the brand does not own
"""

import ipaddress
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from urllib.parse import urlsplit

import tldextract

from .text import URL_RE, normalise

# Bundled public-suffix snapshot: no network call at start-up or per request.
_extract = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)

# Zones where registration is restricted to verified institutions. RBI made IDRBT the
# exclusive registrar for .bank.in (circular RBI/2025-26/28, 22 April 2025).
TRUSTED_ZONES = ("bank.in", "fin.in", "gov.in", "nic.in")

SHORTENERS = frozenset(
    [
        "bit.ly",
        "tinyurl.com",
        "cutt.ly",
        "is.gd",
        "rb.gy",
        "t.ly",
        "bitly.ws",
        "shorturl.at",
        "shrtco.de",
        "bit.do",
        "ow.ly",
        "goo.gl",
        "t.co",
        "tiny.cc",
        "v.gd",
        "s.id",
        "rebrand.ly",
        "shorturl.asia",
        "u.to",
        "urlz.fr",
        "gg.gg",
        "qrco.de",
        "lnkd.in",
        "surl.li",
        "clck.ru",
    ]
)
FREE_HOSTS = [
    "web.app",
    "firebaseapp.com",
    "vercel.app",
    "netlify.app",
    "ngrok.io",
    "ngrok-free.app",
    "blogspot.com",
    "weebly.com",
    "wixsite.com",
    "github.io",
    "pages.dev",
    "workers.dev",
    "glitch.me",
    "herokuapp.com",
    "000webhostapp.com",
    "duckdns.org",
    "repl.co",
    "sites.google.com",
]
SUSPICIOUS_TLDS = frozenset(
    [
        "xyz",
        "top",
        "club",
        "online",
        "site",
        "icu",
        "buzz",
        "click",
        "link",
        "live",
        "vip",
        "work",
        "shop",
        "fun",
        "rest",
        "cam",
        "gq",
        "cf",
        "tk",
        "ml",
        "ga",
        "monster",
        "cyou",
        "sbs",
        "cfd",
        "bond",
        "quest",
        "lol",
        "pw",
        "ws",
        "loan",
        "win",
        "bid",
    ]
)

# Characters that look like ASCII letters. "rn" -> "m" and "vv" -> "w" are handled below.
_CONFUSABLE = str.maketrans(
    {
        "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i",
        "ј": "j", "ѕ": "s", "ԁ": "d", "һ": "h", "ӏ": "l", "к": "k", "т": "t", "м": "m",
        "в": "b", "н": "h", "ո": "n", "α": "a", "ο": "o", "ρ": "p", "ν": "v", "κ": "k",
        "ι": "i", "τ": "t", "ɡ": "g", "ı": "i", "0": "o", "1": "l", "3": "e", "5": "s",
        "8": "b", "$": "s", "@": "a",
    }
)  # fmt: skip


# Words that follow a short brand name in phishing domains: sbikyc.com, pnbcard.in.
_SCAM_SUFFIX = r"(?:kyc|bank|net|yono|pan|card|online|login|verif|update)"


@dataclass(frozen=True)
class DomainVerdict:
    host: str
    kind: str  # official | homoglyph | typosquat | brand_misuse | unknown
    brand: str | None = None


@dataclass(frozen=True)
class _Brand:
    name: str
    keywords: tuple[str, ...]
    domains: frozenset[str]


@lru_cache(maxsize=1)
def brands() -> tuple[_Brand, ...]:
    raw = json.loads(files("scamshield").joinpath("data/official_domains.json").read_text("utf-8"))
    return tuple(
        _Brand(b["name"], tuple(b["keywords"]), frozenset(b["domains"])) for b in raw["brands"]
    )


def extract_urls(text: str) -> list[str]:
    """Links in a message, including bare domains such as `sbi-kyc.xyz/login`."""
    found = []
    for m in URL_RE.finditer(normalise(text)):
        url = m.group(0).rstrip(".,;:!?)]}'\"")
        host = host_of(url)
        if not host:
            continue
        explicit = re.match(r"(?:https?://|www\.)", url, re.I)
        # Bare "word.word" counts only with a real public suffix: "bill.was" is a typo, not a link.
        if not explicit and not _is_plausible_bare_domain(url, host):
            continue
        if url not in found:
            found.append(url)
    return found


def _is_plausible_bare_domain(url: str, host: str) -> bool:
    ext = _extract(host)
    if not ext.suffix or not ext.domain:
        return False
    # "account.Please" / "today.Call" is a missing space after a full stop.
    last = url.split("/")[0].rsplit(".", 1)[-1]
    return not (last[:1].isupper() and last[1:].islower())


def host_of(url: str) -> str:
    """Lower-case hostname, with punycode decoded so homoglyphs become visible."""
    if "://" not in url:
        url = "http://" + url
    try:
        host = (urlsplit(url).hostname or "").strip(".")
    except ValueError:
        return ""
    labels = []
    for label in host.split("."):
        if label.startswith("xn--"):
            try:
                label = label[4:].encode("ascii").decode("punycode")
            except (UnicodeError, ValueError):
                pass
        labels.append(label)
    return ".".join(labels)


def is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def registered_domain(host: str) -> str:
    ext = _extract(host)
    return f"{ext.domain}.{ext.suffix}" if ext.domain and ext.suffix else host


def in_zone(host: str, zone: str) -> bool:
    return host == zone or host.endswith("." + zone)


def is_official(host: str) -> bool:
    return any(in_zone(host, z) for z in TRUSTED_ZONES) or any(
        in_zone(host, d) for b in brands() for d in b.domains
    )


def skeleton(label: str) -> str:
    """Fold lookalike characters: 'раytm' (Cyrillic) and 'paytrn' both become 'paytm'."""
    return label.casefold().translate(_CONFUSABLE).replace("rn", "m").replace("vv", "w")


def edit_distance(a: str, b: str) -> int:
    """Damerau-Levenshtein with adjacent swaps costing 1 ('patym' is one slip)."""
    prev2: list[int] = []
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cost = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
            if i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == cb:
                cost = min(cost, prev2[j - 2] + 1)
            cur.append(cost)
        prev2, prev = prev, cur
    return prev[-1]


def _max_edits(length: int) -> int:
    """Short names collide by accident ('jio' vs 'bio'), so they get no edit budget."""
    return 0 if length < 5 else 1 if length < 9 else 2


def classify_host(host: str) -> DomainVerdict:
    host = host.casefold()
    if not host or is_ip(host):
        return DomainVerdict(host, "unknown")
    if is_official(host):
        return DomainVerdict(host, "official")

    label = _extract(host).domain or host.split(".")[0]
    names = [(b, n) for b in brands() for n in {*b.keywords, *(d.split(".")[0] for d in b.domains)}]

    folded = skeleton(label)
    for b, n in names:
        if folded == skeleton(n) and label != n and len(n) >= 3:
            return DomainVerdict(host, "homoglyph", b.name)
    for b, n in names:
        budget = _max_edits(len(n))
        if budget and label != n and edit_distance(label, n) <= budget:
            return DomainVerdict(host, "typosquat", b.name)

    # Brand used as a token anywhere in the host: sbi-kyc.xyz, sbi.co.in.verify.top.
    # Long keywords also match inside a word (paytmkyc.in); short ones must be whole tokens,
    # or 'jio' and 'pnb' would match unrelated names.
    tokens = set(re.split(r"[^a-z]+", skeleton(host)))
    squashed = re.sub(r"[^a-z]", "", skeleton(label))
    for b in brands():
        for k in b.keywords:
            s = skeleton(k)
            if s in tokens or (len(s) >= 5 and s in squashed):
                return DomainVerdict(host, "brand_misuse", b.name)
            if len(s) < 5 and re.match(s + _SCAM_SUFFIX, squashed):
                return DomainVerdict(host, "brand_misuse", b.name)
    return DomainVerdict(host, "unknown")


def is_shortener(host: str) -> bool:
    return registered_domain(host) in SHORTENERS


def is_free_host(host: str) -> bool:
    return any(in_zone(host, h) for h in FREE_HOSTS)


def has_suspicious_tld(host: str) -> bool:
    return host.rsplit(".", 1)[-1] in SUSPICIOUS_TLDS
