# ScamShield

[![CI](https://github.com/ManishKadem26/scamshield/actions/workflows/ci.yml/badge.svg)](https://github.com/ManishKadem26/scamshield/actions/workflows/ci.yml)

A Telegram bot and REST API that checks suspicious SMS, WhatsApp messages and links, and explains
**why** a message looks like a scam. It focuses on scams common in India: fake KYC updates, UPI PIN
tricks, prizes, job offers, electricity threats and fake bank websites.

## The problem

India's Ministry of Finance told Parliament that 12.64 lakh UPI fraud incidents, worth ₹981 crore,
were recorded in 2024-25 ([Lok Sabha reply, 15 Dec 2025](https://eparlib.sansad.in/bitstream/123456789/3018042/1/AU2481_5bIzKk.pdf)).
For April to November 2026 the ministry reported 19.45 lakh cases worth ₹1,701.29 crore
([Free Press Journal, 21 Dec 2026](https://freepressjournal.in/tech/upi-fraud-cases-surge-eightfold-to-1945-lakh-amount-involved-crosses-1700-crore-in-fy27)).

Spam filters say yes or no. A parent holding a frightening message needs to know *why* it is
suspicious and what to do next.

## Example

> Dear customer your SBI account will be blocked today. Update KYC at http://sbi-kyc-update.xyz

```text
🔴 LIKELY SCAM

Why:
• The link “sbi-kyc-update[.]xyz” uses the name of State Bank of India, but it is not on our list of its official websites.
• It threatens that an account, card or SIM will be blocked or closed.
• It pushes you to update KYC, PAN or Aadhaar details.
• It pairs that message with a link that is not a known official website.
```

## How it works

```mermaid
flowchart LR
    T[Telegram bot] --> C[Checker]
    A[REST API] --> C
    C --> R[Rules<br/>English, Hinglish, Hindi]
    C --> D[Lookalike-domain check]
    C --> M[ML model<br/>TF-IDF + logistic regression]
    C -.optional.-> G[Google Safe Browsing]
    R --> S[Combined score]
    D --> S
    M --> S
    G -.-> S
    S --> V[Verdict and reasons]
    V --> DB[(SQLite<br/>hashes and verdicts only)]
```

1. **Rules** look for signs such as "enter your PIN to receive money". Each one has a plain reason.
2. **The domain check** compares links with official domains, using lookalike letters and edit distance.
   It trusts `.bank.in`, which [RBI](https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=12837)
   reserves for banks.
3. **The ML model** scores the wording.
4. **The combined score** is 30% rules and 70% ML. Decisive signs, such as a fake bank link, set a
   minimum score. The model alone can never say LIKELY SCAM.

The reasoning behind each choice is in [docs/DECISIONS.md](docs/DECISIONS.md).

## Results

Measured on a held-out test set by `scripts/evaluate.py`, which also writes this table. "Flagged"
means SUSPICIOUS or LIKELY SCAM.

<!-- results:start -->
<!-- results:end -->

**Accuracy is misleading here.** A bot that always answers "safe" would be about 68% accurate on this
test set and catch nothing. Recall shows how many scams are caught. The false-positive rate shows how
often a genuine message is flagged.

### What this means

* The combined system and ML alone are **not clearly different** on this test. The rules earn their
  place by giving reasons, and by checking links, which the public data hides.
* **Main weakness:** about a quarter of genuine Indian service messages are marked at least SUSPICIOUS.
  Only 3.8% reach LIKELY SCAM (1.9% on the separate bank-alert probe). There were only 215 genuine
  Indian examples to train on.
* Labels for the Indian test messages are AI-assisted and awaiting human review, and unclear messages
  were removed. Treat these numbers as provisional. See [data/README.md](data/README.md).
* Hindi and Hinglish performance is not measured, because the test data has almost none.

### Error analysis

Every mistake is saved in [false_positives.csv](reports/false_positives.csv) and
[false_negatives.csv](reports/false_negatives.csv).

* **29 false alarms:** 26 are genuine service messages, such as order updates, card notices and wallet
  receipts. Many mention a bank, an amount and a phone number, as scams do.
* **27 misses:** 11 are Indian scams, mostly loan-approval lures and payment requests from accounts named
  like "Phonepe cashback". The other 16 are older spam, some of it hard to tell from normal chat.

### Transformer comparison

**Decision: keep the baseline.** The rule was fixed before the run: switch only if recall at 1% FPR rises
by at least 2 points without flagging more genuine Indian messages. DistilBERT did not meet it.

| Model | Precision | Recall | Recall at 1% FPR | False-positive rate | Genuine Indian SMS flagged | Bank-alert probe flagged |
|---|---|---|---|---|---|---|
| TF-IDF + LR (kept) | 92.5% | 94.6% | 86.9% | 3.5% | 28.3% | 40.4% |
| DistilBERT multilingual | 92.3% | 94.1% | 85.1% | 3.6% | 29.2% | 44.2% |

It also took 43 minutes to train on a GitHub CPU, against a few seconds, and needs
35 ms per message there. Caveats: this is one run with one random seed, and DistilBERT trained on
5,853 of the 7,696 training messages because the rest set its threshold. MuRIL was not tested.
Full output: [transformer.json](reports/transformer.json). Reproduce it from **Actions → Transformer experiment**.

## Run it

Needs Python 3.11.

```bash
git clone https://github.com/ManishKadem26/scamshield && cd scamshield
python3.11 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.lock && pip install --no-deps -e .
python scripts/train.py
pytest

cp .env.example .env                                    # add your Telegram token
python -m scamshield.bot                                # the bot
uvicorn --factory scamshield.api:create_app             # the API, docs at localhost:8000/docs
```

Or run both with Docker: `docker compose up --build`. To host it, see [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

### Call the API

```bash
curl localhost:8000/v1/check -H 'Content-Type: application/json' \
  -d '{"text": "Enter your UPI PIN to receive Rs 5000"}'
```

From Java, for example a payments ledger:

```java
var request = HttpRequest.newBuilder(URI.create("http://localhost:8000/v1/check"))
    .header("Content-Type", "application/json")
    .timeout(Duration.ofSeconds(3))
    .POST(HttpRequest.BodyPublishers.ofString(objectMapper.writeValueAsString(Map.of("text", message))))
    .build();
```

| Endpoint | Purpose |
|---|---|
| `POST /v1/check` | Verdict, score, reasons and signal names |
| `POST /v1/feedback` | Say whether a verdict was correct |
| `GET /v1/stats`, `GET /metrics` | Totals as JSON, or as a small page |
| `GET /health` | Status and model version |

## Privacy

* **Stored:** a keyed hash of the Telegram id and of the message, the verdict, which rules fired, and 👍/👎.
* **Not stored:** message text, names, usernames or phone numbers.
* **Donating a message** is a separate choice that needs a second tap. Phone numbers, emails, UPI ids and
  long numbers are masked first. Names can't be detected reliably, and the bot says so.
* `/forget` deletes everything linked to a user.
* Safe Browsing is off by default, because it sends links to Google.

## Usage

TODO: fill in with **real** numbers from `/stats`, with the date. Don't estimate.

| Measured on | Messages checked | Unique users | Ratings | User-reported accuracy |
|---|---|---|---|---|
| | | | | |

## Limits

ScamShield can be wrong. "No scam signs found" is not a guarantee. It reads text only, not screenshots.
If you have lost money in India, call **1930** or report it at [cybercrime.gov.in](https://cybercrime.gov.in).
