# Decisions, in interview form

**Why rules and ML together?** Rules explain themselves and work on scams the data doesn't contain,
such as lookalike links. ML catches wording nobody wrote a rule for. In the test, rules alone caught
about 60% of scams and ML about 95%, but ML alone cannot give a reason.

**Why is the combination a weighted average?** I first used noisy-OR. On training folds it caught
fewer scams at the same false-alarm rate, because one weak rule could override a confident model.
The average won, so I switched before opening the test set.

**Why can some rules override the model?** The public data masks links, so the model has never seen a
lookalike domain. Its opinion there is worthless, so a lookalike link sets a minimum score.

**Why can't the model alone say LIKELY SCAM?** The strongest warning should always come with a reason
the user can check.

**Why group near-duplicates?** One scam template appears 1,305 times. A random split would put copies
in both train and test, and the score would measure memory.

**Why weight by source and label?** Before weighting, the model flagged 55% of genuine Indian service
messages on training folds, because it had learned "Indian bank words mean scam". After weighting it
was 19% at the same cut-off.

**Why character n-grams?** Scammers write "eK.Y.C" and "Electrlclty", and Hinglish has no fixed
spelling. Parts of words survive those changes.

**Why HMAC and not SHA-256 for user ids?** Telegram ids are numbers. Anyone could hash them all and
compare. A secret key prevents that.

**Why SQLite?** One machine and few writes. It needs no server and one file to back up. I would move
to Postgres when I need more than one machine.

**Why train inside the Docker build?** The model is rebuilt from committed data with pinned
libraries. There is no unexplained binary in git, and pickle files are only loaded if we made them.

**Why long polling?** It needs no domain, certificate or open port.

**Why is Safe Browsing off by default?** It sends users' links to Google. That should be a choice.

**What changed after the first test run?** Trying new messages by hand, I found "digital arrest" was
called SAFE: the training data predates that scam, so the model outvoted the rule. I added a digital
arrest rule and minimum scores for five scam types the data barely covers. The test scores did not
change, because the test set has no such messages. Unit tests cover them instead.

**Why not a transformer?** I tested multilingual DistilBERT on the same data. Recall at 1% FPR was
85.1%, against 86.9% for the baseline, and it flagged slightly more genuine Indian messages. That
failed the rule I had set in advance, so I kept the simpler model. Both models make the same kind of
mistake, which suggests the limit is the data, not the model.
