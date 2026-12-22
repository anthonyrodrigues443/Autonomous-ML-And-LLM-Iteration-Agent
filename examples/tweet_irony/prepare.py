"""Build the irony eval set: the task a minimal prompt is worst at.

    python prepare.py            # download + write data.csv
    python prepare.py --rows 1200

SemEval-2018 Task 3A via cardiffnlp/tweet_eval. Chosen because the literature is
consistent that LLMs underperform on irony: it needs pragmatic reasoning about the
gap between what a sentence says and what it means, which is exactly the kind of
judgement a prompt can teach and a bare task line cannot.

**The labels were originally hashtags, and they are gone.** SemEval built this set
by collecting tweets tagged #irony / #sarcasm / #not, then STRIPPING those tags.
Verified on a 300-row sample before writing anything: zero rows carry them. If they
had survived, a prompt could score by reading a hashtag and every number here would
be meaningless.

**0/1 becomes words.** The model reads its answer options, so `ironic` / `not
ironic` carries meaning that `1` / `0` does not.

**It is already balanced** (roughly 50/50 in the source), so no resampling is
needed and none is done: a balanced sample that had to be forced would be a
different distribution from the one the benchmark reports.

Fetched through the HuggingFace rows API rather than the parquet file, so no
parquet engine is needed for a prep script.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

BASE = "https://datasets-server.huggingface.co/rows"
DATASET, CONFIG, SPLIT = "cardiffnlp/tweet_eval", "irony", "train"
HERE = Path(__file__).parent
OUT = HERE / "data.csv"

DEFAULT_ROWS = 1200
_PAGE = 100  # the rows API's maximum per request
_NAMES = {0: "not ironic", 1: "ironic"}

# The tags SemEval used as labels. Their absence is the whole reason this set is
# scoreable, so it is asserted rather than assumed.
_LABEL_TAG = re.compile(r"#(irony|sarcasm|sarcastic|not)\b", re.IGNORECASE)


def fetch(rows: int) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for offset in range(0, rows, _PAGE):
        query = urllib.parse.urlencode(
            {
                "dataset": DATASET,
                "config": CONFIG,
                "split": SPLIT,
                "offset": offset,
                "length": min(_PAGE, rows - offset),
            }
        )
        with urllib.request.urlopen(f"{BASE}?{query}") as response:
            payload = json.load(response)
        batch = [r["row"] for r in payload["rows"]]
        if not batch:
            break
        out.extend(batch)
        print(f"  fetched {len(out)}/{rows}", flush=True)
    return out


def build(rows: int) -> None:
    raw = fetch(rows)
    leaked = [r for r in raw if _LABEL_TAG.search(r["text"])]
    if leaked:
        raise SystemExit(
            f"{len(leaked)} rows still carry the hashtag SemEval used as the label "
            f"(e.g. {leaked[0]['text'][:70]!r}). Scoring against them would measure "
            "whether the model can read a hashtag. Refusing to write the file."
        )

    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["tweet", "verdict"])
        for row in raw:
            text = " ".join(str(row["text"]).split())
            writer.writerow([text, _NAMES[int(row["label"])]])

    counts: dict[str, int] = {}
    for row in raw:
        counts[_NAMES[int(row["label"])]] = counts.get(_NAMES[int(row["label"])], 0) + 1
    print(f"wrote {OUT} ({len(raw)} rows)")
    print("  " + ", ".join(f"{name}: {n}" for name, n in sorted(counts.items())))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    build(parser.parse_args().rows)


if __name__ == "__main__":
    main()
