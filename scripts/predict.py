"""Run the model on documents and write the predicted entities.

    python -m scripts.predict --model models/CU1-PARTAGES-Qwen3-8B-XML-Roles \\
        --data data/my_reports/ --output outputs/predictions.jsonl [--cas-dir outputs/cas/]

Output: one JSON line per document {"id", "entities": [{start, end, label, text, role}]};
with --cas-dir, also one UIMA CAS JSON file per document (to review in INCEpTION).
The document text is not copied into the JSONL output.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from src.data import load_documents, to_cas, write_jsonl
from src.model import DEFAULT_MODEL, Decoder


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="model folder or Hugging Face repository id; downloaded if missing",
    )
    ap.add_argument("--data", required=True, help="folder of .txt / CAS .json files, or a .jsonl")
    ap.add_argument("--output", required=True, help="output .jsonl")
    ap.add_argument("--cas-dir", default=None, help="also write one CAS JSON per document here")
    ap.add_argument("--device", choices=["cuda", "cpu"], default=None)
    ap.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="chunks generated together (lower it if out of memory)",
    )
    args = ap.parse_args()

    docs = load_documents(args.data)
    t0 = time.perf_counter()
    model = Decoder.load(args.model, device=args.device, batch_size=args.batch_size)
    print(f"model loaded in {time.perf_counter() - t0:.0f}s", flush=True)
    t0 = time.perf_counter()
    preds = model.predict([d["text"] for d in docs])
    dt = time.perf_counter() - t0
    rows = []
    for d, ents in zip(docs, preds):
        rows.append(
            {
                "id": d["id"],
                "entities": [dict(e, text=d["text"][e["start"] : e["end"]]) for e in ents],
            }
        )
    write_jsonl(args.output, rows)
    if args.cas_dir:
        out = Path(args.cas_dir)
        out.mkdir(parents=True, exist_ok=True)
        for d, ents in zip(docs, preds):
            (out / f"{d['id']}.json").write_text(
                json.dumps(to_cas(d["text"], ents), ensure_ascii=False), encoding="utf-8"
            )
    n = sum(len(p) for p in preds)
    print(
        f"{len(docs)} documents, {n} entities, {dt:.0f}s ({dt / max(len(docs), 1):.2f}s/doc)"
        f" → {args.output}"
    )


if __name__ == "__main__":
    main()
