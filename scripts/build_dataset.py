"""Build the frozen train/test split and the genuine-bank-SMS probe set.

    python scripts/build_dataset.py            # downloads to data/raw, writes data/processed

Decisions that matter:
* Every download is pinned by SHA-256, so the dataset cannot change silently.
* Exact duplicates are removed after masking numbers and links.
* Near-duplicates are clustered and a whole cluster goes to ONE side of the split.
  Scam campaigns resend one template with small edits. A plain random split would
  put copies of the same template in train and test and inflate every score.
* Label corrections come from data/annotations.csv; rows marked "unclear" are dropped.
* The split is sticky: a message already in test.csv never moves to train.
"""

import argparse
import csv
import hashlib
import io
import json
import re
import tarfile
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from scamshield.text import ml_text

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT, LABELLED = ROOT / "data/raw", ROOT / "data/processed", ROOT / "data/labelled"
TEST_PERCENT = 20
FIELDS = ["id", "text", "label", "source", "group"]

IMC_COMMIT = "a6175560b57387199871e51fbef6bc523d2516b4"
PROBE_COMMIT = "e5363133cb41d8bf5f0ddf2c1ab1231dade89bb3"
SOURCES = {
    # Mirror of the UCI file. Message counts are checked against the UCI page below.
    "uci.tsv": (
        "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv",
        "7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d",
    ),
    "imc25.csv": (
        "https://raw.githubusercontent.com/reportsmishing/Smishing-Dataset-IMC25/"
        f"{IMC_COMMIT}/dataset/final_dataset_output.csv",
        "1bbd1e9e82c3ea023112207b80da268a5c4a07d2353c2b0898360ab037fa9a64",
    ),
    "probe.tar.gz": (
        "https://codeload.github.com/harshsingh-io/indian-bank-sms-parser/tar.gz/" + PROBE_COMMIT,
        None,  # GitHub archives are not byte-stable; the commit hash pins the content.
    ),
}

INDIA_RE = re.compile(
    r"\b(sbi|yono|hdfc|icici|axis bank|kotak|pnb|paytm|phonepe|kyc|e-?kyc|aadhaa?r|upi|pan ?card"
    r"|electricity|bijli|lakhs?|crores?|bsnl|airtel|jio|flipkart|rs\.? ?\d)\b",
    re.I,
)


def download(name: str) -> Path:
    url, sha = SOURCES[name]
    path = RAW / name
    if not path.exists():
        print("downloading", url)
        with urllib.request.urlopen(url, timeout=120) as r:
            path.write_bytes(r.read())
    if sha and hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise SystemExit(f"{name}: checksum mismatch. Delete it and retry; do not ignore this.")
    return path


def load_uci():
    rows = [ln.split("\t", 1) for ln in download("uci.tsv").read_text("utf-8").splitlines()]
    counts = Counter(label for label, _ in rows)
    assert counts == {"ham": 4827, "spam": 747}, counts  # as published by UCI
    for label, text in rows:
        yield text, int(label == "spam"), "uci"


def load_imc():
    """Real scam texts reported by the public. Only the India-related subset is used."""
    csv.field_size_limit(10**8)
    with download("imc25.csv").open(encoding="utf-8", errors="replace", newline="") as f:
        for r in csv.DictReader(f):
            text = r["text"].strip()
            india = r["original_network_country"] == "IND" or INDIA_RE.search(text)
            # "spam" is advertising and "wrong number" is often just "hi": neither is a
            # reliable scam label for a single message, so both are left out.
            if (
                india
                and r["language"] in ("English", "Hindi")
                and r["scam_type"] not in ("spam", "wrong number", "")
                and 25 <= len(text) <= 1000
            ):
                yield text, 1, "imc25_india"


def load_annotations() -> dict[str, str]:
    """Label corrections. The IMC'25 texts are public REPORTS, and people also reported real
    bank and telecom messages, so its labels cannot be taken at face value. See data/README.md."""
    with (ROOT / "data/annotations.csv").open(encoding="utf-8", newline="") as f:
        return {r["id"]: r["label"] for r in csv.DictReader(f)}


def load_labelled():
    """Messages you collected and labelled with scripts/label.py (reviewed rows only)."""
    path = LABELLED / "india_labelled.csv"
    if path.exists():
        with path.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r["label"] in ("scam", "genuine"):
                    yield r["text"], int(r["label"] == "scam"), "own_india"


def load_probe():
    """Masked genuine Indian bank/wallet alerts from an MIT-licensed parser's fixtures."""
    with tarfile.open(download("probe.tar.gz")) as tar:
        for m in sorted(tar.getmembers(), key=lambda m: m.name):
            if "/tests/fixtures/" not in m.name or not m.name.endswith(".json"):
                continue
            if "/exbank/" in m.name:  # an invented bank, not a real format
                continue
            d = json.load(tar.extractfile(m))
            if re.fullmatch(r"\+?\d{10,}", d["sender"]):  # the fixtures' fake-sender cases
                continue
            yield d["text"], 0, "probe_genuine_bank"


def shingles(text: str) -> set[str]:
    words = re.findall(r"\w+", text)
    return {" ".join(words[i : i + 2]) for i in range(max(1, len(words) - 1))}


def cluster(texts: list[str], threshold: float = 0.5) -> list[int]:
    """Union-find over word-bigram Jaccard similarity, using an inverted index."""
    parent = list(range(len(texts)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    sets = [shingles(t) for t in texts]
    index = defaultdict(list)
    for i, s in enumerate(sets):
        overlap = Counter(j for g in s for j in index[g])
        for j, shared in overlap.items():
            if shared / (len(s) + len(sets[j]) - shared) >= threshold:
                parent[find(i)] = find(j)
        for g in s:
            index[g].append(i)
    return [find(i) for i in range(len(texts))]


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def read_ids(name: str) -> set[str]:
    path = OUT / name
    if not path.exists():
        return set()
    with path.open(encoding="utf-8", newline="") as f:
        return {r["id"] for r in csv.DictReader(f)}


def write(name: str, rows: list[dict]) -> None:
    buf = io.StringIO()
    w = csv.DictWriter(buf, FIELDS, lineterminator="\n")
    w.writeheader()
    w.writerows(sorted(rows, key=lambda r: r["id"]))
    (OUT / name).write_text(buf.getvalue(), encoding="utf-8")


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    seen: dict[str, dict] = {}
    conflicts, raw_counts = set(), Counter()
    for text, label, source in [*load_uci(), *load_imc(), *load_labelled()]:
        raw_counts[f"{source}/{'scam' if label else 'genuine'}"] += 1
        key = re.sub(r"\W+", " ", ml_text(text)).strip()
        if not key:
            continue
        if key in seen:
            if seen[key]["label"] != label:
                conflicts.add(key)
            continue
        seen[key] = {"id": sha(key), "text": text, "label": label, "source": source, "key": key}
    rows = [r for k, r in seen.items() if k not in conflicts]

    old_test, old_train = read_ids("test.csv"), read_ids("train.csv")
    groups = defaultdict(list)
    for r, g in zip(rows, cluster([r["key"] for r in rows]), strict=True):
        groups[g].append(r)
    notes = load_annotations()
    dropped = Counter()
    train, test = [], []
    for members in groups.values():
        gid = min(m["id"] for m in members)
        in_test = any(m["id"] in old_test for m in members)
        if not in_test and not any(m["id"] in old_train for m in members):
            in_test = int(gid, 16) % 100 < TEST_PERCENT
        side = test if in_test else train
        for m in members:
            m["group"] = gid
            m.pop("key")
            note = notes.get(m["id"])
            if note == "unclear":
                dropped["test" if in_test else "train"] += 1
                continue
            if note:
                m["label"] = int(note == "scam")
            side.append(m)

    probe = {}
    for text, label, source in load_probe():
        i = sha(ml_text(text))
        probe[i] = {"id": i, "text": text, "label": label, "source": source, "group": i}

    write("train.csv", train)
    write("test.csv", test)
    write("probe_genuine_bank.csv", list(probe.values()))
    summary = {
        "raw": dict(raw_counts),
        "after_exact_dedup": len(rows),
        "label_conflicts_dropped": len(conflicts),
        "near_duplicate_groups": len(groups),
        "largest_group": max(map(len, groups.values())),
        "train": dict(Counter(f"{r['source']}/{r['label']}" for r in train)),
        "test": dict(Counter(f"{r['source']}/{r['label']}" for r in test)),
        "unclear_dropped": dict(dropped),
        "probe_genuine_bank": len(probe),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
