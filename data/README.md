# Data

| Source | Used for | Rows used | Licence |
|---|---|---|---|
| [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (Almeida & Hidalgo) | Everyday chat (genuine) and older, mostly UK spam | 5,099 after removing duplicates | CC BY 4.0 |
| [IMC'25 smishing dataset](https://github.com/reportsmishing/Smishing-Dataset-IMC25) (Agarwal et al., *Fishing for Smishing*, ACM IMC 2025, [doi](https://doi.org/10.1145/3730567.3764431)) | Real texts reported by the public as scams; India-related subset only | 4,003 after removing duplicates and unclear rows | CC BY 4.0 |
| [indian-bank-sms-parser](https://github.com/harshsingh-io/indian-bank-sms-parser) test fixtures | False-alarm probe: masked genuine bank and wallet alert formats. **Never trained on.** | 52 | MIT, © its author |
| `labelled/india_labelled.csv` | Messages collected by the project author | none yet | private, git-ignored |

The UCI file is downloaded from a GitHub mirror, then checked by SHA-256 and by its class counts
(4,827 ham, 747 spam). Exact URLs, commits and checksums are in `scripts/build_dataset.py`.
Changes made to the sources: filtered, deduplicated and relabelled as described below.

## Problems found in the data, and what was done

**1. The scam labels were not reliable.** The IMC'25 texts come from public reports, and people
also report genuine messages: OTPs, debit alerts, data-usage notices. All 524 Indian test messages
were read and judged: 302 scams, 106 genuine, 116 unclear (adverts, cut-off text, payment
requests that could be either). Unclear messages were dropped. In training, 268 message groups
that looked like service messages were judged the same way. Other training labels are unchanged,
so some noise remains there.

> **These judgements are AI-assisted and still need human review.** They are in `annotations.csv`
> with `human_reviewed = no`. Run `python scripts/label.py review --split test` before quoting the
> results as final. Dropping unclear messages also makes the test set easier than real life.

**2. Masks gave the answer away.** The scam source hides links as `<URL>`; the chat source does
not. A model would learn "`<URL>` means scam". `ml_text()` maps masks and real links to one token.

**3. Copies.** Scammers resend one template. The largest group has 1,305 near-identical messages.
Groups are found by word-pair overlap, and a whole group goes to either train or test, never both.

**4. Origin and label are mixed up.** Most Indian messages are scams, and most genuine ones are
chat from other countries. `sample_weights()` balances the classes within each source, and results
are reported separately for each kind of message.

## Remaining gaps

* Hindi script appears in only 28 training and 3 test messages, and Hinglish is rare. Performance on
  both is **not measured**.
* Few genuine Indian bank messages and no genuine Hinglish chat. This causes most false alarms.
* Real links are masked, so lookalike-domain detection is covered by unit tests, not the test set.
* The sources are older than today's scams. New scripts such as "digital arrest" are barely covered.

## Adding your own messages

```bash
python scripts/label.py add
python scripts/build_dataset.py && python scripts/train.py && python scripts/evaluate.py
```

Prioritise **genuine** bank, delivery and electricity SMS, plus Hinglish chat. Ask before using
someone else's message. `data/labelled/` is git-ignored, but `build_dataset.py` copies those rows
into `processed/*.csv`, which **is** committed. Check for names before you commit.
