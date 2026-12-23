# 15 interview questions with short answers

Say these in your own words. If you can't explain one, read the file it names first.

**1. What does it do, and for whom?** It checks a suspicious message and says how risky it looks and
why. It is for students and parents in India who get fake KYC, prize and electricity messages.

**2. Why not report accuracy?** On my test set, a bot that always says "safe" is 68% accurate and
catches nothing. I report recall and the false-positive rate instead. (`scripts/evaluate.py`)

**3. What are your results?** On 1,406 held-out messages: 93.9% recall, 93.5% precision and a 3.0%
false-positive rate. The weak spot is genuine Indian service SMS: 24.5% are marked at least
SUSPICIOUS, though only 3.8% LIKELY SCAM.

**4. Isn't 24.5% bad?** Yes, and it's why SUSPICIOUS says "check in the official app", not "this is a
scam". The cause is data: I had about 200 genuine Indian examples to train on. The fix is to collect more.

**5. How did you prevent data leakage?** I grouped near-identical messages and kept each group on one
side. I also mapped the dataset's `<URL>` mask and real links to one token. (`scripts/build_dataset.py`)

**6. What surprised you in the data?** Many "scam" reports were genuine bank messages. I relabelled
the Indian test messages with AI help and dropped the unclear ones. *(Say how many you reviewed yourself.)*

**7. Did the combined system beat ML alone?** Barely. Their intervals overlap: recall was 93.9% against
94.6%, with a slightly lower false-positive rate. The rules earn their place through reasons and link checks.

**8. How does lookalike detection work?** Four steps: exact match to official domains, then folding
lookalike letters, then edit distance, then brand names on domains the brand doesn't own. Short names
like "jio" get no edit distance, to avoid false matches. (`domains.py`)

**9. Why logistic regression and not a transformer?** I tested both. Multilingual DistilBERT reached
85.1% recall at 1% FPR, against 86.9%. I had decided in advance to switch only for a gain of 2 points
without more false alarms, so I kept the model that is faster and easier to explain. It was one run, and
I didn't test MuRIL.

**10. How do you protect privacy?** I store a keyed hash and the verdict, never the text. Donating a
message is a separate two-tap choice, and numbers are masked first. A test checks the text isn't in the database.

**11. What happens if someone gets the database?** They see hashes, verdicts and donated messages. They
can't reverse the user hashes without the secret, which is kept outside the database.

**12. How could a scammer beat it?** With an image, new wording, or a clean domain with no brand name.
The bot never promises a message is safe for that reason.

**13. How would you scale it?** Postgres instead of SQLite, Redis for rate limits, a Telegram webhook,
and several API copies behind a load balancer. The checker itself keeps no state.

**14. How would a bank use this, and what would you change?** As one signal in a customer-support tool,
through `POST /v1/check`. It would need calibrated scores, audit logs, monitoring for drift, and review
by the bank's own risk team.

**15. Is user-reported accuracy the real accuracy?** No. Few people rate, and those who do are not
typical. It helps me find mistakes, but the held-out test is the measurement.
