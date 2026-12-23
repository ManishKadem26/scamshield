"""Evaluate rules-only, ML-only and combined on the held-out test set.

    python scripts/evaluate.py            # writes reports/ and the table in README.md
    python scripts/evaluate.py --check    # CI: also fail if results regress
    python scripts/evaluate.py --tune     # out-of-fold numbers on TRAIN, for choosing thresholds

Why accuracy is not the headline: a bot that calls everything "safe" is about 68% accurate on
this test set while catching nothing. In real use scams are rarer, so it would look better still.
We report recall (scams caught) next to the false-positive rate (genuine messages flagged).
"""

import argparse
import csv
import json
import re
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import average_precision_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold

from scamshield import rules
from scamshield.model import build_pipeline, sample_weights
from scamshield.scoring import LIKELY_SCAM_AT, SUSPICIOUS_AT, combine

ROOT = Path(__file__).resolve().parents[1]
DATA, REPORTS = ROOT / "data/processed", ROOT / "reports"
# "Flagged" cut-offs. Each was picked on out-of-fold training predictions.
THRESHOLDS = {"rules": 0.35, "ml": 0.55, "combined": SUSPICIOUS_AT}
TARGET_FPR = 0.01
# CI floor, set a little under the first committed result. It catches regressions, not noise.
FLOOR = {"recall": 0.85, "max_fpr": 0.05}


def read(name: str) -> dict:
    with (DATA / name).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return {
        "id": [r["id"] for r in rows],
        "text": np.array([r["text"] for r in rows], dtype=object),
        "y": np.array([int(r["label"]) for r in rows]),
        "source": np.array([r["source"] for r in rows]),
        "group": np.array([r["group"] for r in rows]),
    }


def scores(texts, ml) -> tuple[dict[str, np.ndarray], list]:
    hits = [rules.check(t) for t in texts]
    return {
        "rules": np.array([rules.score(h) for h in hits]),
        "ml": np.asarray(ml),
        "combined": np.array([combine(h, p) for h, p in zip(hits, ml, strict=True)]),
    }, hits


def recall_at_fpr(y, s, target=TARGET_FPR) -> float:
    fpr, tpr, _ = roc_curve(y, s, drop_intermediate=False)
    return float(tpr[fpr <= target].max())


def metrics(y, s, threshold) -> dict:
    p = s >= threshold
    tp, fp = int((p & (y == 1)).sum()), int((p & (y == 0)).sum())
    fn, tn = int((~p & (y == 1)).sum()), int((~p & (y == 0)).sum())
    precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-9),
        "fpr": fp / max(fp + tn, 1),
        "recall_at_1pct_fpr": recall_at_fpr(y, s),
        "average_precision": float(average_precision_score(y, s)),
        "accuracy": (tp + tn) / len(y),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def bootstrap(d, s, threshold, n=1000) -> dict:
    """95% interval, resampling whole near-duplicate groups because copies are not independent."""
    rng = np.random.default_rng(0)
    _, inv = np.unique(d["group"], return_inverse=True)
    k, p, y = inv.max() + 1, s >= threshold, d["y"]
    pos, neg = np.bincount(inv, y == 1, k), np.bincount(inv, y == 0, k)
    tp, fp = np.bincount(inv, p & (y == 1), k), np.bincount(inv, p & (y == 0), k)
    draws = rng.integers(0, k, (n, k))
    out = {
        "recall": tp[draws].sum(1) / pos[draws].sum(1),
        "fpr": fp[draws].sum(1) / neg[draws].sum(1),
    }
    return {m: [float(q) for q in np.quantile(v, [0.025, 0.975])] for m, v in out.items()}


def slices(d, s, threshold) -> dict:
    p, y, india = s >= threshold, d["y"], d["source"] != "uci"
    return {
        "recall_india_scams": float(p[(y == 1) & india].mean()),
        "recall_uk_spam": float(p[(y == 1) & ~india].mean()),
        "fpr_everyday_chat": float(p[(y == 0) & ~india].mean()),
        "fpr_india_service_sms": float(p[(y == 0) & india].mean()),
    }


def out_of_fold(d) -> np.ndarray:
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=0)
    ml = np.zeros(len(d["y"]))
    for a, b in folds.split(d["text"], d["y"] * 2 + (d["source"] != "uci"), d["group"]):
        w = sample_weights(d["y"][a].tolist(), d["source"][a].tolist())
        m = build_pipeline().fit(d["text"][a], d["y"][a], clf__sample_weight=w)
        ml[b] = m.predict_proba(d["text"][b])[:, 1]
    return ml


def tune() -> None:
    d = read("train.csv")
    all_scores, _ = scores(d["text"], out_of_fold(d))
    print("Out-of-fold on TRAIN (test set not touched)")
    for name, s in all_scores.items():
        for t in (0.25, 0.35, 0.45, 0.55, 0.65, 0.75):
            print(f"{name:9} >= {t:.2f}", {k: round(v, 3) for k, v in slices(d, s, t).items()})


def write_errors(d, s, hits) -> dict:
    p, y = s >= SUSPICIOUS_AT, d["y"]
    counts = {}
    for name, mask in (("false_positives", p & (y == 0)), ("false_negatives", ~p & (y == 1))):
        counts[name] = int(mask.sum())
        with (REPORTS / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["id", "source", "score", "rules", "text"])
            for i in sorted(np.flatnonzero(mask), key=lambda i: -s[i]):
                fired = " ".join(h.rule for h in hits[i])
                w.writerow([d["id"][i], d["source"][i], f"{s[i]:.2f}", fired, d["text"][i]])
    return counts


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def table(res: dict) -> str:
    names = {"rules": "Rules only", "ml": "ML only (TF-IDF + LR)", "combined": "**Combined**"}
    out = [
        "| System | Precision | Recall | F1 | False-positive rate | Recall at 1% FPR |",
        "|---|---|---|---|---|---|",
    ]
    for k, label in names.items():
        m = res["test"][k]
        lo, hi = m["ci95"]["recall"]
        out.append(
            f"| {label} | {pct(m['precision'])} | {pct(m['recall'])} ({pct(lo)}–{pct(hi)}) | "
            f"{m['f1']:.3f} | {pct(m['fpr'])} | {pct(m['recall_at_1pct_fpr'])} |"
        )
    out += [
        "",
        "Where each system is strong and weak:",
        "",
        "| System | Indian scams caught | UK spam caught | Everyday chat flagged | "
        "Genuine Indian service SMS flagged | Genuine bank alerts flagged (separate probe) |",
        "|---|---|---|---|---|---|",
    ]
    for k, label in names.items():
        c = res["test"][k]["slices"]
        out.append(
            f"| {label} | {pct(c['recall_india_scams'])} | {pct(c['recall_uk_spam'])} | "
            f"{pct(c['fpr_everyday_chat'])} | {pct(c['fpr_india_service_sms'])} | "
            f"{pct(res['probe'][k])} |"
        )
    c = res["test"]["combined"]["confusion"]
    n = res["n"]
    out += [
        "",
        f"Combined confusion matrix: {c['tp']} scams caught, {c['fn']} missed, "
        f"{c['fp']} genuine messages flagged, {c['tn']} passed.",
        "",
        f"Test set: {n['test']} messages ({n['test_scam']} scam). Probe: {n['probe']} masked genuine "
        "bank and wallet alerts from a source never used in training. Brackets show the 95% bootstrap "
        "interval over near-duplicate groups.",
    ]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--tune", action="store_true")
    args = ap.parse_args()
    if args.tune:
        return tune()

    REPORTS.mkdir(exist_ok=True)
    model = joblib.load(ROOT / "models/baseline.joblib")
    d, probe = read("test.csv"), read("probe_genuine_bank.csv")
    s, hits = scores(d["text"], model["pipeline"].predict_proba(d["text"])[:, 1])
    ps, _ = scores(probe["text"], model["pipeline"].predict_proba(probe["text"])[:, 1])

    res = {
        "model": model["version"],
        "n": {"test": len(d["y"]), "test_scam": int(d["y"].sum()), "probe": len(probe["y"])},
        "always_safe_accuracy": float((d["y"] == 0).mean()),
        "test": {},
        "probe": {k: float((ps[k] >= t).mean()) for k, t in THRESHOLDS.items()},
    }
    for k, t in THRESHOLDS.items():
        res["test"][k] = {
            "threshold": t, **metrics(d["y"], s[k], t),
            "ci95": bootstrap(d, s[k], t), "slices": slices(d, s[k], t),
        }  # fmt: skip
    res["test"]["combined"]["likely_scam_only"] = slices(d, s["combined"], LIKELY_SCAM_AT)
    res["probe"]["combined_likely_scam"] = float((ps["combined"] >= LIKELY_SCAM_AT).mean())
    res["errors"] = write_errors(d, s["combined"], hits)

    (REPORTS / "metrics.json").write_text(json.dumps(res, indent=2) + "\n")
    md = table(res)
    (REPORTS / "evaluation.md").write_text(md + "\n", encoding="utf-8")
    readme = ROOT / "README.md"
    if readme.exists():
        marks = r"(<!-- results:start -->\n).*?(\n<!-- results:end -->)"
        text = readme.read_text(encoding="utf-8")
        new = re.sub(marks, lambda m: m[1] + md + m[2], text, flags=re.S)
        readme.write_text(new, encoding="utf-8")
    print(md)

    c = res["test"]["combined"]
    if args.check and (c["recall"] < FLOOR["recall"] or c["fpr"] > FLOOR["max_fpr"]):
        raise SystemExit(f"REGRESSION: recall {c['recall']:.3f}, FPR {c['fpr']:.3f}, floor {FLOOR}")


if __name__ == "__main__":
    main()
