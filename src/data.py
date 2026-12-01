"""Reading and writing documents.

Internal format, one dict per document:
    {"id": "CU1_0001", "text": "...", "entities": [
        {"start": 9, "end": 13, "label": "FIRST_NAME", "role": "Patient"}, ...]}

Accepted inputs (see README, "Input data"):
- a folder of UIMA CAS JSON files (INCEpTION export, same format as the CU1 evaluation
  references): annotations of type webanno.custom.EntiteAnonymisation with the features
  Categorie and RolePER / RoleLOC / RoleNUM;
- a folder of .txt files (no annotation, for prediction only);
- a JSONL file, one document per line, as above ("sublabel" is accepted for "role").
"""

from __future__ import annotations

import collections
import json
import random
from pathlib import Path

from .schema import ALLOWED_ROLES, FAMILY, LABELS, ROLE_FIELD

ENTITY_TYPE = "webanno.custom.EntiteAnonymisation"


class DataError(ValueError):
    pass


def _clean_entities(doc_id, text, raw, stats):
    """Checks offsets, labels and roles; drops what cannot be used, counting why."""
    out, seen = [], set()
    for e in raw:
        label = e.get("label")
        try:
            start, end = int(e["start"]), int(e["end"])
        except (KeyError, TypeError, ValueError):
            stats["dropped: no offsets"] += 1
            continue
        if label not in LABELS:
            stats[f"dropped: unknown label {label!r}"] += 1
            continue
        if not (0 <= start < end <= len(text)):
            stats["dropped: offsets outside the text"] += 1
            continue
        if (start, end, label) in seen:
            stats["dropped: duplicate"] += 1
            continue
        seen.add((start, end, label))
        ent = {"start": start, "end": end, "label": label}
        role = e.get("role") or e.get("sublabel")
        fam = FAMILY.get(label)
        if role:
            if fam and role in ALLOWED_ROLES[fam]:
                ent["role"] = role
            else:
                stats[f"role ignored: {role!r} on {label}"] += 1
        elif fam:
            stats["entity without role"] += 1
        out.append(ent)
    return sorted(out, key=lambda x: (x["start"], x["end"], x["label"]))


def read_cas(path, stats=None):
    """One UIMA CAS JSON file → document (text = sofaString, entities from Categorie/Role*)."""
    stats = stats if stats is not None else collections.Counter()
    path = Path(path)
    with path.open(encoding="utf-8") as fh:
        cas = json.load(fh)
    feats = cas.get("%FEATURE_STRUCTURES") or []
    text = next((f["sofaString"] for f in feats if f.get("sofaString") is not None), None)
    if text is None:
        raise DataError(f"{path.name}: no sofaString (is it a UIMA CAS JSON file?)")
    raw = []
    for f in feats:
        if f.get("%TYPE") != ENTITY_TYPE:
            continue
        ent = {"start": f.get("begin"), "end": f.get("end"), "label": f.get("Categorie")}
        for field in ROLE_FIELD.values():
            if f.get(field):
                ent["role"] = f[field]
        raw.append(ent)
    return {"id": path.stem, "text": text, "entities": _clean_entities(path.stem, text, raw, stats)}


def read_jsonl(path, stats=None):
    stats = stats if stats is not None else collections.Counter()
    docs = []
    with Path(path).open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if not line.strip():
                continue
            row = json.loads(line)
            text = row.get("text")
            if not isinstance(text, str):
                raise DataError(f"{path}, line {i + 1}: missing 'text'")
            doc_id = str(row.get("id") or row.get("note_id") or f"doc{i:05d}")
            ents = row.get("entities")
            docs.append(
                {
                    "id": doc_id,
                    "text": text,
                    "entities": None
                    if ents is None
                    else _clean_entities(doc_id, text, ents, stats),
                }
            )
    return docs


def read_predictions(path, docs, stats=None):
    """Prediction file of scripts/predict.py ({"id", "entities"}, no text) → entity lists in
    the order of `docs` (offsets and labels checked against each document's text)."""
    stats = stats if stats is not None else collections.Counter()
    by_id = {}
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                by_id[str(row["id"])] = row.get("entities") or []
    missing = [d["id"] for d in docs if d["id"] not in by_id]
    if missing:
        raise DataError(f"{len(missing)} documents have no prediction (e.g. {missing[:3]})")
    return [_clean_entities(d["id"], d["text"], by_id[d["id"]], stats) for d in docs]


def load_documents(path, stats=None):
    """Folder of CAS .json, folder of .txt, or a .jsonl file."""
    stats = stats if stats is not None else collections.Counter()
    path = Path(path)
    if path.is_file() and path.suffix == ".jsonl":
        docs = read_jsonl(path, stats)
    elif path.is_dir():
        jsons = sorted(path.glob("*.json"))
        txts = sorted(path.glob("*.txt"))
        if jsons:
            docs = [read_cas(p, stats) for p in jsons]
        elif txts:
            docs = [
                {"id": p.stem, "text": p.read_text(encoding="utf-8"), "entities": None}
                for p in txts
            ]
        else:
            raise DataError(f"{path}: no .json (CAS) or .txt file found")
    else:
        raise DataError(f"{path}: expected a folder (CAS .json or .txt files) or a .jsonl file")
    ids = [d["id"] for d in docs]
    if len(set(ids)) != len(ids):
        raise DataError(f"{path}: duplicate document ids")
    return docs


def has_gold(docs):
    return all(d.get("entities") is not None for d in docs)


def describe(docs):
    """Counts for a quick check of the data (no text is printed)."""
    labels = collections.Counter(e["label"] for d in docs for e in d.get("entities") or [])
    roles = collections.Counter(
        (FAMILY[e["label"]], e["role"])
        for d in docs
        for e in d.get("entities") or []
        if e.get("role")
    )
    n_words = sum(len(d["text"].split()) for d in docs)
    return {
        "documents": len(docs),
        "words": n_words,
        "entities": sum(labels.values()),
        "labels": dict(labels.most_common()),
        "roles": {f"{k[0]}/{k[1]}": v for k, v in sorted(roles.items())},
    }


def split(docs, dev_ratio=0.1, seed=42):
    """Random document-level train / dev split (deterministic for a given seed)."""
    idx = list(range(len(docs)))
    random.Random(seed).shuffle(idx)
    n_dev = max(1, round(len(docs) * dev_ratio)) if len(docs) > 1 else 0
    dev_idx = set(idx[:n_dev])
    return (
        [d for i, d in enumerate(docs) if i not in dev_idx],
        [d for i, d in enumerate(docs) if i in dev_idx],
    )


def write_jsonl(path, docs):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for d in docs:
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")


def to_cas(text, entities):
    """Document → UIMA CAS JSON (same layout as the CU1 evaluation), e.g. to review the
    predictions in INCEpTION."""
    feats = [
        {
            "%ID": 1,
            "%TYPE": "uima.cas.Sofa",
            "sofaNum": 1,
            "sofaID": "_InitialView",
            "mimeType": "text",
            "sofaString": text,
        }
    ]
    members = [1]
    for i, e in enumerate(entities, start=2):
        fs = {
            "%ID": i,
            "%TYPE": ENTITY_TYPE,
            "@sofa": 1,
            "begin": e["start"],
            "end": e["end"],
            "Categorie": e["label"],
        }
        if e.get("role") and e["label"] in FAMILY:
            fs[ROLE_FIELD[FAMILY[e["label"]]]] = e["role"]
        feats.append(fs)
        members.append(i)
    str_range = {"%RANGE": "uima.cas.String"}
    type_def = {
        "%NAME": ENTITY_TYPE,
        "%SUPER_TYPE": "uima.tcas.Annotation",
        **{
            k: {"%NAME": k, **str_range}
            for k in ("Categorie", "RolePER", "RoleLOC", "RoleNUM", "CodeType")
        },
    }
    return {
        "%TYPES": {ENTITY_TYPE: type_def},
        "%FEATURE_STRUCTURES": feats,
        "%VIEWS": {"_InitialView": {"%SOFA": 1, "%MEMBERS": members}},
    }
