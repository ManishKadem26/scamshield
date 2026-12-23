"""Explainable rule layer. Each hit carries a reason a non-technical person can read.

Weights are hand-set judgements of how strongly one signal ALONE suggests a scam. They
combine with noisy-OR, 1 - prod(1 - w): independent weak signals add up, the score stays
within 0..1, and one hit can never lower another.

Rules were written from data/processed/train.csv and public advisories, never from test.csv.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass

from . import domains
from .text import PHONE_RE, has_masked_url, normalise


@dataclass(frozen=True)
class Hit:
    rule: str
    weight: float
    reason: str


def _any(*parts: str) -> re.Pattern[str]:
    return re.compile("|".join(f"(?:{p})" for p in parts), re.I)


# --- vocabulary (English | Hinglish | Hindi) -------------------------------------------
# \b is not used around Devanagari: Python treats vowel signs as non-word characters.
_SECRET = r"\b(?:otp|o\.t\.p|m?pin|upi pin|cvv|password|passcode|verification code)\b"
_ASK = (
    r"\b(?:share|send|tell|give|provide|forward|reply with|confirm your|enter your"
    r"|bata(?:o|iye|ye|do|na|en|ein)|bhej(?:o|iye|e|en|ein|do)?|de ?do|dijiye)\b"
)
_NEGATION = _any(
    r"\b(?:do not|don'?t|dont|never|not to|no one|nobody|avoid|mat|na kare?n?|nahi)\b",
    r"not? (?:ask|share)", r"\bnever asks?\b", r"(?:^|\s)(?:न|ना|मत|नहीं)\s",
)  # fmt: skip

SECRET_REQUEST = _any(
    rf"{_ASK}.{{0,30}}{_SECRET}",
    rf"{_SECRET}.{{0,20}}\b(?:bata|bhej|share kar|send kar|de ?do|dijiye)",
    r"(?:ओटीपी|पिन|OTP|PIN).{0,20}(?:बताएं|बताइए|बताओ|भेजें|भेजो|साझा करें|शेयर करें)",
)
PIN_TO_RECEIVE = _any(
    r"\bpin\b.{0,50}\b(?:to )?(?:receive|get|claim|accept|credit|collect)\b",
    r"\b(?:receive|claim|get|collect|accept)\b.{0,50}\b(?:enter|put|type|dal\w*)\b.{0,15}\bpin\b",
    r"\bpin (?:dal|daal|enter)\w*.{0,40}\b(?:paise?|paisa|payment|amount|cashback)\b",
    r"\b(?:paise?|cashback|refund|payment)\b.{0,40}\bpin (?:dal|daal|enter)",
    r"\bscan\b.{0,30}\b(?:qr|code)\b.{0,30}\b(?:receive|get|claim)\b",
    r"(?:पैसे|राशि|कैशबैक).{0,40}(?:पिन|PIN) (?:डाल|दर्ज)",
)
COLLECT_REQUEST = _any(
    r"\b(?:accept|approve|authori[sz]e)\b.{0,30}\b(?:collect|payment|upi|money) request\b",
    r"\b(?:has requested|collect request|requested money|requested payment)\b",
)
ACCOUNT_THREAT = _any(
    r"\b(?:account|a/?c|acct|card|sim|wallet|net ?banking|yono|kyc|ekyc|fastag|number|service"
    r"|paytm|upi|documents?|pan)\b.{0,60}\b(?:block|suspend|de-?activat|clos|expir|hold|freez"
    r"|frozen|discontinu|disabl|terminat|restrict|disconnect|stopp?ed|band)\w*",
    r"\b(?:block|suspend|de-?activat|clos|band)\w*.{0,25}\b(?:account|a/?c|sim|card|khata)\b",
    r"(?:खाता|अकाउंट|कार्ड|सिम|केवाईसी|KYC).{0,40}(?:बंद|ब्लॉक|निलंबित|समाप्त)",
)
KYC_UPDATE = _any(
    r"\b(?:update|verify|verification|re-?verify|complete|link|submit|pending|validate"
    r"|re-?validate|unblock)\b.{0,40}\b(?:e?-?kyc|pan ?(?:card|no|number|details)?|aadh?aa?r)\b",
    r"\b(?:e?-?kyc|pan ?card|aadh?aa?r(?: card)?)\b.{0,40}\b(?:update|updat\w+|verif\w+|pending"
    r"|expired?|suspended|karwa\w*|kara\w*|kare\w*)\b",
    r"(?:केवाईसी|KYC|पैन|आधार).{0,30}(?:अपडेट|सत्यापि|वेरिफ)",
)
POWER_THREAT = _any(
    r"\b(?:electri\w*|power|bijli|light)\b.{0,80}\b(?:disconnect\w*|dis-?connect\w*|cut|off"
    r"|kat(?:i|a|e)?|kaat)\b",
    r"बिजली.{0,50}(?:काट|कट|बंद)",
)
PRIZE = _any(
    r"\b(?:winner|won|win|lottery|lotto|lucky draw|jackpot|kbc|prize|inaam|inam|jeet\w*)\b"
    r".{0,80}(?:\brs\b|₹|£|\blakhs?\b|\bcrores?\b|\bprize\b|\bcash\b|\bcar\b|\bxuv|\baward\b|\bgift\b|\d{3,})",
    r"\b(?:lakhs?|crores?|prize|reward points?|cashback)\b.{0,60}\b(?:claim|won|winner|redeem|expir\w+)\b",
    r"\bclaim (?:your|ur|the|now|code)\b",
    r"\bwon\b.{0,20}\d[\d.,]* ?(?:lakh|crore|lac)",
    r"(?:लॉटरी|ईनाम|इनाम|विजेता|जीत)",
)
JOB = _any(
    r"\b(?:part[- ]?time|work from home|ghar baithe|online job|hiring|vacanc\w+|job offer)\b"
    r".{0,120}(?:\bearn\b|\bdaily\b|\bper day\b|\bsalary\b|\bkama\w*|\brs\b|₹|\bwhatsapp\b|\d{3,})",
    r"\bjob is (?:very )?(?:simple|easy)\b",
    r"\bearn\b.{0,40}(?:\bdaily\b|\bper day\b|\ba day\b|\bfrom home\b)",
    r"\b(?:like|rate|review)\b.{0,30}\b(?:youtube|videos?|hotels?|google maps)\b.{0,60}\b(?:earn|paid|rs)\b",
    r"(?:घर बैठे|नौकरी).{0,60}(?:कमा|रुपये|कॉल)",
)
UPFRONT_FEE = _any(
    r"\b(?:registration|processing|service|file|security|courier|customs?|delivery|clearance)"
    r" (?:fees?|charges?|deposit|duty)\b.{0,60}\b(?:pay|deposit|send|jama|rs)\b",
    r"\b(?:pay|deposit|send)\b.{0,40}\b(?:registration|processing|security|customs?|clearance)"
    r" (?:fees?|charges?|deposit|duty)\b",
    r"\bregistration (?:service )?charges?\b",
)
# "Rent your land for a mobile tower": the victim pays an advance "tax" or fee.
TOWER = _any(r"\btower\b.{0,120}\b(?:advance|rent|lagwa\w*)\b", r"टावर.{0,60}(?:लगवा|किराया|एडवांस)")
DEBT_PRESSURE = _any(
    r"\bloan\b.{0,80}\b(?:necessary measures|contact your (?:relatives|family|contacts)|pay the debt"
    r"|pay off the loan)\b",
)
CARD_DETAILS = _any(
    r"\b(?:need|send|share|give|provide|bhej\w*)\b.{0,25}\b(?:atm|debit|credit) card (?:details|number|photo)\b"
)
# Not a real legal procedure: police and courts never arrest anyone over a video call.
DIGITAL_ARREST = _any(
    r"\bdigital(?:ly)? arrest\w*", r"डिजिटल अरेस्ट",
    r"\b(?:cbi|police|customs|narcotics|ed|trai)\b.{0,80}\b(?:stay|remain|join|come) on (?:the |a )?(?:video )?call\b",
)  # fmt: skip
LEGAL_THREAT = _any(
    r"\b(?:legal (?:action|notice|case)|arrest warrant|face arrest|(?:will|to) be arrested|litigation"
    r"|court (?:case|notice|summons)|police (?:case|complaint)|cbi|money laundering)\b",
    r"\b(?:fir|warrant)\b.{0,40}\b(?:against you|filed|issued|registered)\b",
    r"(?:गिरफ्तार|कानूनी कार्रवाई|वारंट)",
)
INVESTMENT = _any(
    r"\b(?:guaranteed|assured|fixed)\b.{0,20}\b(?:returns?|profits?|income)\b",
    r"\bdouble (?:your )?(?:money|investment)\b|\bpaisa double\b",
    r"\b(?:stock|trading|crypto|share market|ipo)\b.{0,60}\b(?:whatsapp|telegram) (?:group|channel)\b",
)
NEW_NUMBER = _any(
    r"\b(?:mum|mom|dad|papa|mummy|beta|uncle)\b.{0,60}\b(?:new number|phone (?:broke|lost)|lost my phone)\b",
    r"\b(?:emergency|hospital|accident)\b.{0,80}\b(?:send|transfer|bhej\w*)\b.{0,30}\b(?:money|rs|paise?|₹)",
)
REMOTE_APP = _any(
    r"\b(?:any ?desk|team ?viewer|quick ?support|rust ?desk|screen ?shar\w+)\b",
    r"\.apk\b|\bdownload apk\b|\binstall\b.{0,20}\bapk\b",
)
URGENCY = _any(
    r"\b(?:immediate\w*|urgent\w*|asap|right now|tonight|last (?:chance|date|day)|final (?:notice|reminder)"
    r"|act now|hurry|within \d+ ?(?:hrs?|hours?|min\w*)|in \d+ ?(?:hrs?|hours?|min\w*)|today only"
    r"|expires? today|will be \w+ today)\b",
    r"\b(?:turant|jaldi|abhi|aaj (?:raat|hi)|fauran)\b",
    r"(?:तुरंत|जल्दी|आज रात|अभी|शीघ्र)",
)
CALL_TO_NUMBER = _any(
    r"\b(?:call|contact|whats ?app|dial|phone|ph|msg|message|helpline|care|officer)\b",
    r"(?:कॉल|संपर्क|फोन)",
)
_INDIAN_MOBILE = re.compile(r"(?<!\d)(?:\+?91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}(?!\d)")
_MASKED_PHONE = re.compile(r"<(?:PHONE_NUMBER|UK_NHS)>")
_ODD_PHONE = re.compile(
    r"(?<![\w+])(?:\+(?!91)\d{1,3}[\s-]?\d{7,12}|[6-9](?:[\s.-]\d{1,3}){4,9})(?!\w)"
)

# Filter-dodging spellings: "eK.Y.C", "K Y C", "Y0NO", "electricit.y", "electri city".
_OBFUSCATED = _any(
    r"\be?-?k[. ]y[. ]c\b", r"\by0n[o0]\b", r"\bdis-connect", r"\bs[.]b[.]i\b",
    r"\belectri(?:cit)?[. ]+(?:city|y)\b", r"\b[a-z]{2,}0[a-z]+\b",
)  # fmt: skip


def deobfuscate(text: str) -> str:
    """Undo the spelling tricks seen in training scams, so one rule covers all variants."""
    text = re.sub(r"(?<=\w)['’`](?=\w)", "", text)
    text = re.sub(r"\b(e?)-?k[. ]y[. ]c\b", r"\1kyc", text, flags=re.I)
    text = re.sub(r"\bs[.]b[.]i\b", "sbi", text, flags=re.I)
    text = re.sub(r"(?<=[a-z])0(?=[a-z])", "o", text, flags=re.I)
    text = re.sub(r"\by0n[o0]\b", "yono", text, flags=re.I)
    text = re.sub(r"\belectri(?:cit)?[. ]+(?:city|y)\b", "electricity", text, flags=re.I)
    return re.sub(r"[()\[\]*_]", " ", text)


def _asks_for_secret(text: str) -> bool:
    """True if a secret is requested and the request itself is not a 'never share' warning."""
    for m in SECRET_REQUEST.finditer(text):
        window = text[max(0, m.start() - 30) : m.end() + 20]
        if not _NEGATION.search(window):
            return True
    return False


def _link_hits(text: str) -> Iterable[Hit]:
    for url in domains.extract_urls(text):
        host = domains.host_of(url)
        v = domains.classify_host(host)
        if v.kind == "official":
            continue
        if v.kind in ("homoglyph", "typosquat"):
            yield Hit(
                "lookalike_domain", 0.85,
                f"The link goes to “{host}”, which imitates {v.brand} but is not its website.",
            )  # fmt: skip
        elif v.kind == "brand_misuse":
            yield Hit(
                "brand_misuse", 0.75,
                f"The link “{host}” uses the name of {v.brand}, but it is not on our list of "
                "its official websites.",
            )  # fmt: skip
        if domains.is_ip(host):
            yield Hit("ip_link", 0.7, "The link is a bare number address, not a named website.")
        elif domains.is_shortener(host):
            yield Hit(
                "short_link", 0.35, f"The link is shortened ({host}), which hides where it goes."
            )
        elif domains.is_free_host(host):
            yield Hit(
                "free_host", 0.35, f"The link is on free web hosting ({host}). Banks don't do this."
            )
        elif domains.has_suspicious_tld(host):
            yield Hit(
                "suspicious_tld", 0.35, f"The link has an ending scammers often use ({host})."
            )


def check(text: str) -> list[Hit]:
    """All rule hits for a message, strongest first, one per rule."""
    clean = normalise(text)
    t = deobfuscate(clean)
    hits: list[Hit] = []

    def add(rule: str, weight: float, reason: str) -> None:
        hits.append(Hit(rule, weight, reason))

    if PIN_TO_RECEIVE.search(t) and not _NEGATION.search(t):
        add("pin_to_receive", 0.9, "It says to enter a PIN or scan a QR code to receive money. "
            "A UPI PIN is only ever needed to SEND money.")  # fmt: skip
    if _asks_for_secret(t) or CARD_DETAILS.search(t):
        add(
            "secret_request",
            0.8,
            "It asks for an OTP, PIN, CVV, password or card details. "
            "No real bank asks for these in a message.",
        )
    if REMOTE_APP.search(t):
        add("remote_app", 0.75, "It wants you to install an app file or a screen-sharing app, "
            "which can give a stranger control of your phone.")  # fmt: skip
    if COLLECT_REQUEST.search(t):
        add("collect_request", 0.45, "It mentions a payment request. "
            "Approving one takes money OUT of your account.")  # fmt: skip

    power = POWER_THREAT.search(t)
    threat = ACCOUNT_THREAT.search(t)
    kyc = KYC_UPDATE.search(t)
    prize = PRIZE.search(t)
    if power:
        add("power_threat", 0.55, "It threatens to cut your electricity, a very common scam. "
            "Check your bill in your electricity company's own app.")  # fmt: skip
    elif threat:
        add(
            "account_threat",
            0.4,
            "It threatens that an account, card or SIM will be blocked or closed.",
        )
    if kyc:
        add("kyc_update", 0.4, "It pushes you to update KYC, PAN or Aadhaar details.")
    if prize:
        add("prize", 0.5, "It promises a prize, reward or lottery win.")
    if JOB.search(t):
        add("job_offer", 0.5, "It offers easy money or a job out of nowhere.")
    if UPFRONT_FEE.search(t):
        add("upfront_fee", 0.45, "It asks for a fee before you get something.")
    if TOWER.search(t):
        add(
            "tower_rent",
            0.6,
            "It offers rent for a mobile tower on your land, a known advance-fee scam.",
        )
    if DEBT_PRESSURE.search(t):
        add("debt_pressure", 0.4, "It pressures you about a loan. Fake loan apps do this. "
            "Check with the lender directly.")  # fmt: skip
    if DIGITAL_ARREST.search(t):
        add("digital_arrest", 0.85, "It threatens a “digital arrest”. No such thing exists in Indian law. "
            "Real police never arrest anyone or ask for money over a call.")  # fmt: skip
    if LEGAL_THREAT.search(t):
        add("legal_threat", 0.4, "It uses police, court or arrest threats to scare you.")
    if INVESTMENT.search(t):
        add("investment", 0.55, "It promises guaranteed or very high investment returns.")
    if NEW_NUMBER.search(t):
        add("relative_emergency", 0.5, "It claims to be a relative or an emergency that needs money. "
            "Call them on the number you already have.")  # fmt: skip
    if URGENCY.search(t):
        add("urgency", 0.2, "It pressures you to act immediately.")
    if _OBFUSCATED.search(clean):
        add(
            "obfuscation",
            0.3,
            "Key words are misspelt or broken up, a trick to dodge spam filters.",
        )

    lure = power or threat or kyc or prize
    mobile = _INDIAN_MOBILE.search(t) or _MASKED_PHONE.search(text)
    if mobile and CALL_TO_NUMBER.search(t):
        add("call_mobile", 0.4 if lure else 0.15,
            "It asks you to contact a personal mobile number instead of an official helpline.")  # fmt: skip
    if _ODD_PHONE.search(t) and PHONE_RE.search(t):
        add("odd_phone", 0.25, "It has a foreign or strangely written phone number.")

    links = list(_link_hits(text))
    hits.extend(links)
    unverified = has_masked_url(text) or any(
        not domains.is_official(domains.host_of(u)) for u in domains.extract_urls(text)
    )
    if lure and unverified:
        add(
            "lure_with_link",
            0.4,
            "It pairs that message with a link that is not a known official website.",
        )

    best: dict[str, Hit] = {}
    for h in hits:
        if h.rule not in best or h.weight > best[h.rule].weight:
            best[h.rule] = h
    return sorted(best.values(), key=lambda h: -h.weight)


def score(hits: Iterable[Hit]) -> float:
    miss = 1.0
    for h in hits:
        miss *= 1 - h.weight
    return 1 - miss
