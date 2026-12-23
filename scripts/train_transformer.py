"""Fine-tune a multilingual transformer and compare it with the baseline on the same test set.

    pip install -e ".[transformer]"
    python scripts/train_transformer.py                              # DistilBERT multilingual
    python scripts/train_transformer.py --model google/muril-base-cased

Same data, same masking, same class weights as the baseline, so only the model differs.
The transformer is kept only if it wins by the rule in decide(), which was fixed before any
transformer result was seen.
"""

import argparse
import json
import random
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from scamshield.model import sample_weights
from scamshield.text import ml_text

from evaluate import ROOT, THRESHOLDS, metrics, read, slices

OUT = ROOT / "reports/transformer.json"


def fit(name, texts, y, w, epochs, batch, device):
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
    order, steps = np.arange(len(texts)), epochs * int(np.ceil(len(texts) / batch))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min((i + 1) / max(0.1 * steps, 1), max(0.0, (steps - i) / (0.9 * steps)))
    )
    model.train()
    step = 0
    for _ in range(epochs):
        np.random.shuffle(order)
        for i in range(0, len(order), batch):
            ix = order[i : i + batch]
            enc = tok(
                [texts[j] for j in ix],
                padding=True,
                truncation=True,
                max_length=96,
                return_tensors="pt",
            ).to(device)
            loss = torch.nn.functional.cross_entropy(
                model(**enc).logits, torch.tensor(y[ix], device=device), reduction="none"
            )
            loss = (loss * torch.tensor(w[ix], dtype=loss.dtype, device=device)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            if step % 50 == 0:
                print(f"step {step}/{steps} loss {loss.item():.3f}", flush=True)
    return tok, model


@torch.no_grad()
def predict(tok, model, texts, device, batch=64) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(texts), batch):
        enc = tok(
            texts[i : i + batch], padding=True, truncation=True, max_length=96, return_tensors="pt"
        ).to(device)
        out.append(torch.softmax(model(**enc).logits, -1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def decide(base: dict, new: dict) -> bool:
    """Keep it only if recall at 1% FPR rises by at least 2 points AND it does not flag more
    genuine Indian service messages. It costs far more memory and latency, so a tie loses."""
    return (
        new["recall_at_1pct_fpr"] >= base["recall_at_1pct_fpr"] + 0.02
        and new["slices"]["fpr_india_service_sms"] <= base["slices"]["fpr_india_service_sms"]
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--model", default="distilbert/distilbert-base-multilingual-cased")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--limit", type=int, help="smoke test on this many training rows")
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    for f in (random.seed, np.random.seed, torch.manual_seed):
        f(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    d, test, probe = read("train.csv"), read("test.csv"), read("probe_genuine_bank.csv")
    x = [ml_text(t) for t in d["text"]]
    y, src, group = d["y"], d["source"], d["group"]
    # One fold of TRAIN sets the threshold, so that choice never sees the test set.
    folds = StratifiedGroupKFold(8, shuffle=True, random_state=0)
    fit_ix, val_ix = next(folds.split(x, y * 2 + (src != "uci"), group))
    if a.limit:
        fit_ix = np.random.permutation(fit_ix)[: a.limit]
    w = np.array(sample_weights(y[fit_ix].tolist(), src[fit_ix].tolist()))

    t0 = time.time()
    tok, model = fit(a.model, [x[i] for i in fit_ix], y[fit_ix], w, a.epochs, a.batch, device)
    train_s = time.time() - t0
    val = predict(tok, model, [x[i] for i in val_ix], device)
    # Match the baseline's operating point: about 1.5% of genuine validation messages flagged.
    threshold = float(np.quantile(val[y[val_ix] == 0], 0.985))

    s = predict(tok, model, [ml_text(t) for t in test["text"]], device)
    ps = predict(tok, model, [ml_text(t) for t in probe["text"]], device)
    t0 = time.time()
    for t in test["text"][:50]:
        predict(tok, model, [ml_text(t)], device)
    latency = (time.time() - t0) / 50

    baseline = joblib.load(ROOT / "models/baseline.joblib")["pipeline"].predict_proba(test["text"])[
        :, 1
    ]
    res = {
        "model": a.model, "epochs": a.epochs, "train_rows": len(fit_ix), "smoke_test": bool(a.limit),
        "train_seconds": round(train_s), "latency_ms_per_message": round(1000 * latency, 1), "device": device,
        "transformer": {"threshold": threshold, **metrics(test["y"], s, threshold), "slices": slices(test, s, threshold),
                        "probe_flagged": float((ps >= threshold).mean())},
        "baseline": {"threshold": THRESHOLDS["ml"], **metrics(test["y"], baseline, THRESHOLDS["ml"]),
                     "slices": slices(test, baseline, THRESHOLDS["ml"])},
    }  # fmt: skip
    res["keep_transformer"] = decide(res["baseline"], res["transformer"])
    a.out.parent.mkdir(exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
