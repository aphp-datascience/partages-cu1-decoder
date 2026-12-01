"""Evaluation metrics (micro-averaged over documents).

Matching between a predicted and a gold entity of the same type:
- strict: same start and end offsets;
- overlap: character Dice >= 0.8, greedy, as in the CU1 Codabench scoring program.

Reported metrics:
- entity P / R / F1 (span + type), overall and per type;
- joint F1: span + type + role must all be right (entities without role count on span + type);
- role accuracy on matched entities: among role-bearing gold entities that were found,
  share with the right role;
- role accuracy on all gold entities: same, over every role-bearing gold entity (a missed
  entity counts as wrong);
- role F1 end to end: a role is right when the entity is found with the right role; a
  predicted role on an entity absent from the gold counts as a false positive.
"""

from __future__ import annotations

import collections

from .schema import FAMILY


def _dice(a, b):
    o = min(a[1], b[1]) - max(a[0], b[0])
    return 0.0 if o <= 0 else 2 * o / ((a[1] - a[0]) + (b[1] - b[0]))


def match(gold, pred, threshold=1.0):
    """Pairs (gold_idx, pred_idx) of matched entities, per type."""
    pairs = []
    by_label = collections.defaultdict(lambda: ([], []))
    for i, e in enumerate(gold):
        by_label[e["label"]][0].append(i)
    for j, e in enumerate(pred):
        by_label[e["label"]][1].append(j)
    for gi, pj in by_label.values():
        used = set()
        for j in pj:
            p = (pred[j]["start"], pred[j]["end"])
            best, best_i = 0.0, None
            for i in gi:
                if i in used:
                    continue
                d = _dice((gold[i]["start"], gold[i]["end"]), p)
                if d > best:
                    best, best_i = d, i
            if best_i is not None and best >= threshold - 1e-9:
                used.add(best_i)
                pairs.append((best_i, j))
    return pairs


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "fp": fp, "fn": fn}


def evaluate(gold_docs, pred_docs, threshold=1.0, labels=None):
    """gold_docs / pred_docs: lists of entity lists, in the same document order."""
    tp = fp = fn = 0
    jtp = 0
    per = collections.defaultdict(lambda: [0, 0, 0])
    role_matched = role_ok_matched = role_gold = role_pred_unmatched = 0
    confusion = collections.Counter()
    for gold, pred in zip(gold_docs, pred_docs):
        if labels is not None:
            gold = [e for e in gold if e["label"] in labels]
            pred = [e for e in pred if e["label"] in labels]
        pairs = match(gold, pred, threshold)
        tp += len(pairs)
        fp += len(pred) - len(pairs)
        fn += len(gold) - len(pairs)
        for e in gold:
            per[e["label"]][2] += 1
        for e in pred:
            per[e["label"]][1] += 1
        matched_gold = {}
        for i, j in pairs:
            per[gold[i]["label"]][0] += 1
            matched_gold[i] = pred[j]
            g_role = gold[i].get("role") if gold[i]["label"] in FAMILY else None
            p_role = pred[j].get("role") if pred[j]["label"] in FAMILY else None
            jtp += g_role == p_role
        gold_role_of_pred = {j: gold[i] for i, j in pairs}
        for j, p in enumerate(pred):
            if p["label"] in FAMILY and p.get("role"):
                g = gold_role_of_pred.get(j)
                if g is None or not g.get("role"):
                    role_pred_unmatched += 1
        for i, g in enumerate(gold):
            if g["label"] not in FAMILY or not g.get("role"):
                continue
            role_gold += 1
            p = matched_gold.get(i)
            if p is not None:
                role_matched += 1
                role_ok_matched += p.get("role") == g["role"]
                confusion[(FAMILY[g["label"]], g["role"], p.get("role") or "none")] += 1
    per_label = {
        lab: _prf(t, pc - t, gc - t) | {"support": gc} for lab, (t, pc, gc) in sorted(per.items())
    }
    return {
        "matching": "strict" if threshold >= 1.0 else f"overlap (Dice >= {threshold})",
        "entity": _prf(tp, fp, fn),
        "joint": _prf(jtp, tp + fp - jtp, tp + fn - jtp),
        "role_e2e": _prf(role_ok_matched, role_pred_unmatched, role_gold - role_ok_matched),
        "role_accuracy_matched": role_ok_matched / role_matched if role_matched else 0.0,
        "role_accuracy_all": role_ok_matched / role_gold if role_gold else 0.0,
        "role_counts": {
            "gold_with_role": role_gold,
            "matched": role_matched,
            "right_role": role_ok_matched,
        },
        "per_label": per_label,
        "role_confusion": {f"{f} {g}→{p}": n for (f, g, p), n in confusion.most_common()},
    }


def summary_line(name, m):
    return (
        f"{name:28s} entity F1 {m['entity']['f1']:.4f} (P {m['entity']['precision']:.4f} "
        f"R {m['entity']['recall']:.4f})  joint F1 {m['joint']['f1']:.4f}  "
        f"role e2e F1 {m['role_e2e']['f1']:.4f}  role acc. matched "
        f"{m['role_accuracy_matched']:.4f} / all {m['role_accuracy_all']:.4f}"
    )


def report(m):
    lines = [
        f"matching: {m['matching']}",
        summary_line("overall", m),
        "",
        f"{'label':26s} {'P':>7s} {'R':>7s} {'F1':>7s} {'support':>8s}",
    ]
    for lab, s in m["per_label"].items():
        lines.append(
            f"{lab:26s} {s['precision']:7.4f} {s['recall']:7.4f} {s['f1']:7.4f} {s['support']:8d}"
        )
    if m["role_confusion"]:
        lines += [
            "",
            "roles on matched entities (gold → predicted), most frequent first:",
        ]
        lines += [f"  {k}: {v}" for k, v in list(m["role_confusion"].items())[:15]]
    return "\n".join(lines)


HEADLINE = ("entity", "joint", "role_e2e", "role_accuracy_matched", "role_accuracy_all")


def score(gold_docs, pred_docs, labels=None):
    """Metrics with strict matching and with overlap matching (Dice >= 0.8, as in Codabench)."""
    return {
        "strict": evaluate(gold_docs, pred_docs, 1.0, labels),
        "overlap": evaluate(gold_docs, pred_docs, 0.8, labels),
    }


def headline(scores):
    """Main metrics only (no per-type detail), e.g. for a report."""
    return {k: {kk: m[kk] for kk in HEADLINE} for k, m in scores.items()}
