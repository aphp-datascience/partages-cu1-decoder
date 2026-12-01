"""Check annotated data before fine-tuning or evaluation (counts only, no text is printed).

python -m scripts.check_data --data data/my_annotations/
"""

from __future__ import annotations

import argparse
import collections
import json

from src.data import describe, has_gold, load_documents


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True, help="folder of CAS .json / .txt files, or a .jsonl")
    args = ap.parse_args()
    stats = collections.Counter()
    docs = load_documents(args.data, stats)
    print(json.dumps(describe(docs), indent=2, ensure_ascii=False))
    print("annotated:", "yes" if has_gold(docs) else "no (text only)")
    if stats:
        print("\nwarnings (entities dropped or modified while reading):")
        for k, v in stats.most_common():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
