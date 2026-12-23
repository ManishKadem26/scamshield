"""Collect and hand-label messages, or review the AI-assisted labels.

    python scripts/label.py add                   # paste messages one at a time and label them
    python scripts/label.py add --file msgs.txt   # one message per line
    python scripts/label.py review                # confirm or correct data/annotations.csv
    python scripts/label.py review --split test   # start with the test set: it matters most

Only add messages you received or that someone agreed to share. Numbers, emails and UPI ids
are masked before saving, but remove people's names yourself.
"""

import argparse
import csv
from datetime import date
from pathlib import Path

from scamshield.text import redact

ROOT = Path(__file__).resolve().parents[1]
OWN = ROOT / "data/labelled/india_labelled.csv"
NOTES = ROOT / "data/annotations.csv"
OWN_FIELDS = ["text", "label", "category", "source_note", "labelled_on"]
CATEGORIES = [
    "kyc",
    "upi_collect",
    "job",
    "prize",
    "electricity",
    "bank_link",
    "loan",
    "delivery",
    "other",
]
KEYS = {"s": "scam", "g": "genuine", "u": "unclear"}


def ask(prompt: str, valid: dict[str, str]) -> str | None:
    while True:
        k = input(prompt).strip().lower()
        if k == "q":
            return None
        if k in valid:
            return valid[k]
        print("Please type one of:", ", ".join(valid), "or q to stop")


def add(file: Path | None) -> None:
    new = not OWN.exists()
    seen = set()
    if not new:
        with OWN.open(encoding="utf-8", newline="") as f:
            seen = {r["text"] for r in csv.DictReader(f)}
    lines = (
        iter(file.read_text("utf-8").splitlines())
        if file
        else iter(lambda: input("\nMessage (empty to stop): "), "")
    )
    with OWN.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, OWN_FIELDS, lineterminator="\n")
        if new:
            w.writeheader()
        for raw in lines:
            text = redact(raw)
            if not text or text in seen:
                continue
            print("\n" + text)
            label = ask("[s]cam / [g]enuine / [u]nclear / [q]uit: ", KEYS)
            if label is None:
                break
            category = ""
            if label == "scam":
                menu = {str(i): c for i, c in enumerate(CATEGORIES, 1)}
                print("  ".join(f"{i}={c}" for i, c in menu.items()))
                category = ask("Category: ", menu) or "other"
            note = input("Where from? (e.g. my SMS, family WhatsApp): ").strip()
            w.writerow({"text": text, "label": label, "category": category,
                        "source_note": note, "labelled_on": date.today().isoformat()})  # fmt: skip
            f.flush()
            seen.add(text)
    print(f"Saved to {OWN}. Now run: python scripts/build_dataset.py && python scripts/train.py")


def review(split: str) -> None:
    texts = {}
    for name in ("train", "test") if split == "all" else (split,):
        with (ROOT / f"data/processed/{name}.csv").open(encoding="utf-8", newline="") as f:
            texts |= {r["id"]: r["text"] for r in csv.DictReader(f)}
    with NOTES.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    todo = [r for r in rows if r["human_reviewed"] == "no" and r["id"] in texts]
    print(f"{len(todo)} to review. Enter keeps the current label.")
    for n, r in enumerate(todo, 1):
        print(f"\n[{n}/{len(todo)}] {texts[r['id']]}\n  current: {r['label']}")
        label = ask("Enter=keep  s/g/u=change  q=stop: ", {"": r["label"], **KEYS})
        if label is None:
            break
        if label != r["label"]:
            r["label"], r["annotator"] = label, "human"
        r["human_reviewed"] = "yes"
        with NOTES.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    done = sum(r["human_reviewed"] == "yes" for r in rows)
    print(f"{done}/{len(rows)} reviewed. Rebuild the data, retrain and re-evaluate to use changes.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("--file", type=Path)
    r = sub.add_parser("review")
    r.add_argument("--split", choices=["test", "train", "all"], default="all")
    args = p.parse_args()
    add(args.file) if args.cmd == "add" else review(args.split)


if __name__ == "__main__":
    main()
