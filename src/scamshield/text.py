"""Text normalisation shared by the rules, the ML model and the dataset builder.

One function feeds both training and serving, so the model never sees text in
production that was cleaned differently from its training data.
"""

import re
import unicodedata

# Zero-width and bidi characters that scammers insert to break keyword filters.
_INVISIBLE = re.compile(r"[\u00ad\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]")

# Public scam datasets mask personal data as <URL>, <PHONE_NUMBER>, <NAMED_ENTITY> etc.
_MASKED_URL = re.compile(r"<\s*URL\s*>", re.I)
_MASKED_NUMBER = re.compile(r"<\s*(?:PHONE_NUMBER|US_[A-Z_]+|CREDIT_CARD|IN_[A-Z_]+)\s*>")
_MASKED_OTHER = re.compile(r"<\s*[A-Z][A-Z_]+\s*>")

# Explicit scheme or www, or a bare domain. For bare domains the TLD list is
# checked later by tldextract, so "ok.thanks" is not treated as a link.
URL_RE = re.compile(
    r"(?:https?://|www\.)[^\s<>\"']+"
    r"|(?<![@\w.-])(?:[^\W_](?:[\w-]{0,62})\.)+[^\W\d_]{2,24}(?![\w@])(?:[/?#][^\s<>\"']*)?",
    re.I,
)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
UPI_ID_RE = re.compile(r"(?<![\w.])[\w.-]{2,}@[a-z]{2,}\b(?!\.)", re.I)
PHONE_RE = re.compile(r"(?<![\w])(?:\+?\d[\s-]?){9,13}\d(?!\w)")
MONEY_RE = re.compile(r"(?:₹|\brs\.?|\binr\b|£|\$|€)\s?\d[\d,]*(?:\.\d+)?|\b\d[\d,.]*\s?/-", re.I)
NUMBER_RE = re.compile(r"\d[\d,.:/-]*")


def normalise(text: str) -> str:
    """Canonical form for rule matching: NFKC, no invisible characters, tidy spaces."""
    text = unicodedata.normalize("NFKC", text)
    text = _INVISIBLE.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def ml_text(text: str) -> str:
    """Text as the classifier sees it.

    Links, phones, amounts and numbers become tokens. The masks used by public
    datasets map to the SAME tokens or are dropped. Otherwise the literal string
    "<URL>", which only appears in the scam source, would give the label away.
    """
    text = _MASKED_URL.sub(" urltoken ", text)
    text = _MASKED_NUMBER.sub(" numtoken ", text)
    text = _MASKED_OTHER.sub(" ", text)
    text = normalise(text).casefold()
    text = EMAIL_RE.sub(" emailtoken ", text)
    text = URL_RE.sub(" urltoken ", text)
    text = MONEY_RE.sub(" moneytoken ", text)
    # Phones share numtoken with other numbers: masking is inconsistent in the source data.
    text = PHONE_RE.sub(" numtoken ", text)
    text = NUMBER_RE.sub(" numtoken ", text)
    return re.sub(r"\s+", " ", text).strip()


def has_masked_url(text: str) -> bool:
    return bool(_MASKED_URL.search(text))


def redact(text: str) -> str:
    """Strip direct identifiers before a donated message is stored.

    Names cannot be removed reliably, which is why donation is opt-in and the
    prompt tells the user to check for names first.
    """
    text = normalise(text)
    text = EMAIL_RE.sub("<EMAIL>", text)
    text = UPI_ID_RE.sub("<UPI_ID>", text)
    # Keep the host of a link (it is the evidence), drop paths that may hold tokens.
    text = URL_RE.sub(lambda m: re.split(r"(?<!/)[/?#](?!/)", m.group(0), maxsplit=1)[0], text)
    text = PHONE_RE.sub("<PHONE>", text)
    return re.sub(r"\d{4,}", "<NUMBER>", text)
