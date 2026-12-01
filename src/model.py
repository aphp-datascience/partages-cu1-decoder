"""The decoder model: Qwen3-8B (PARTAGES-Qwen3-8B-PDAPT-SLERP) fine-tuned with LoRA, merged.

The model copies the report and adds XML tags around identifying entities:
    Monsieur <FIRST_NAME role="Patient">Jean</FIRST_NAME> <LAST_NAME role="Patient">DUPONT…
Reports are split into chunks of 1,500 characters (300 of overlap); each chunk is tagged
separately (greedy decoding, stopped as soon as the chunk is fully copied), the tags are parsed
and aligned back onto character offsets of the source text, obvious false positives are
filtered and duplicates between overlapping chunks removed.

Same protocol as the released system (training prompt, chunking, stopping, post-processing).
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

from .schema import ALLOWED_ROLES, FAMILY, LABELS

HUB_REPO = "PARTAGES-CU1/CU1-PARTAGES-Qwen3-8B-XML-Roles"
DEFAULT_MODEL = f"models/{HUB_REPO.split('/')[-1]}"

MAX_SEQ_LENGTH = 4096
MAX_NEW_TOKENS = 1024
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 300

# Fixed system prompt, identical to training: do not change it.
SYSTEM_PROMPT = (
    "Tag a French medical report with XML. Copy the text exactly; only add tags.\n"
    "Labels: " + ", ".join(LABELS) + ".\n"
    'Add role="..." only on: FIRST_NAME, LAST_NAME → Patient|Carer|Other; '
    "CITY, COUNTRY, ADDRESS, ZIPCODE → Patient|Hospital|Other; "
    "PHONE_NUMBER, EMAIL_ADDRESS → Patient|Carer|Hospital|Other. Other labels: no role.\n"
)


def resolve_model(path_or_repo=DEFAULT_MODEL):
    """Local model folder; downloads it from the Hugging Face Hub if needed (see the encoder
    repository for the same behaviour)."""
    path = Path(path_or_repo)
    if path.is_dir():
        return path
    if str(path_or_repo) == DEFAULT_MODEL:
        repo_id, local = HUB_REPO, path
    elif "/" in str(path_or_repo) and len(Path(path_or_repo).parts) == 2:
        repo_id, local = str(path_or_repo), Path("models") / Path(path_or_repo).name
        if local.is_dir():
            return local
    else:
        raise SystemExit(f"model folder not found: {path_or_repo}")
    print(f"downloading {repo_id} from the Hugging Face Hub into {local} (16 GB) …", flush=True)
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=repo_id, local_dir=str(local))
    except Exception as exc:
        raise SystemExit(
            f"could not download {repo_id} ({type(exc).__name__}: {exc}).\n"
            "Ask the CU1 team for access, run `hf auth login`, then\n"
            f"  hf download {repo_id} --local-dir {local}\n"
            "On a server without internet access, copy the model folder from another machine."
        ) from exc
    return local


# --------------------------------------------------------------------------- chunking
_SAFE_ABBREV = frozenset(
    {
        "m",
        "mr",
        "mme",
        "mlle",
        "mm",
        "dr",
        "pr",
        "prof",
        "me",
        "st",
        "ste",
        "cf",
        "ex",
        "vve",
        "n°",
        "no",
        "tél",
        "tel",
        "fax",
        "env",
        "etc",
    }
)


def _safe_boundaries(text):
    safe = {m.end() for m in re.finditer(r"\n+[ \t]*", text)}
    for m in re.finditer(r"[.!?;]+\s+", text):
        w = re.search(r"(\S+?)[.!?;]*$", text[: m.start() + 1])
        word = (w.group(1) if w else "").lower()
        if word in _SAFE_ABBREV or (len(word) == 1 and word.isalpha()):
            continue
        safe.add(m.end())
    ws = [m.end() for m in re.finditer(r"\s+", text)]
    return sorted(safe), ws


def _last_in(bounds, lo, hi):
    best = None
    for b in bounds:
        if b > hi:
            break
        if b > lo:
            best = b
    return best


def _first_in(bounds, lo, hi):
    for b in bounds:
        if b >= lo:
            return b if b < hi else None
    return None


def split_into_chunks_safe(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP, min_fill=0.5):
    if len(text) <= chunk_size:
        return [(0, len(text), text)]
    safe, ws = _safe_boundaries(text)
    chunks = []
    start = 0
    while start < len(text):
        ideal_end = start + chunk_size
        if ideal_end >= len(text):
            chunks.append((start, len(text), text[start:]))
            break
        lo = start + int(chunk_size * min_fill)
        end = _last_in(safe, lo, ideal_end) or _last_in(ws, lo, ideal_end) or ideal_end
        chunks.append((start, end, text[start:end]))
        target = max(end - overlap, start + 1)
        nxt = _first_in(safe, target, end) or _first_in(ws, target, end) or target
        start = max(nxt, start + 1)
    return chunks


def _expand_segment_to_fit_input(text, n_tokens, max_input_tokens):
    if n_tokens(text) <= max_input_tokens:
        return [text]
    if len(text) <= 1:
        raise ValueError(f"segment impossible à faire tenir ({len(text)} car.)")
    mid = len(text) // 2
    return _expand_segment_to_fit_input(
        text[:mid], n_tokens, max_input_tokens
    ) + _expand_segment_to_fit_input(text[mid:], n_tokens, max_input_tokens)


# --------------------------------------------------------------------------- XML
_XML_LABELS = sorted(LABELS)
_TAG_RE = re.compile(
    r"<(" + "|".join(_XML_LABELS) + r")(?:\s+role=\"([^\"]+)\")?\s*>(.*?)</\1>", re.DOTALL
)
_INNER_TAG_RE = re.compile(r"</?[A-Z_]+>")
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_ANY_TAG_RE = re.compile(r"</?[A-Z_]+(?:\s+role=\"[^\"]*\")?\s*>")
_LEADING_CLOSE_RE = re.compile(r"(?:</[A-Z_]+>)+")


def strip_thinking(response):
    if not response:
        return response
    return _THINK_RE.sub("", response).strip()


def extract_entities_from_xml(response):
    found = []
    pos = 0
    last = 0
    for m in _TAG_RE.finditer(response):
        pos += len(_INNER_TAG_RE.sub("", response[last : m.start()]))
        inner = _INNER_TAG_RE.sub("", m.group(3))
        value = inner.strip()
        if value:
            lead = len(inner) - len(inner.lstrip())
            start = pos + lead
            ent = {"label": m.group(1), "text": value, "start": start, "end": start + len(value)}
            if m.group(2):
                ent["sublabel"] = m.group(2)
            found.append(ent)
        pos += len(inner)
        last = m.end()
    return found


def align_xml_entities_to_source(entities, source_text, doc_offset=0):
    aligned = []
    for orig in entities:
        label = orig.get("label", "")
        text = orig.get("text") or ""
        sublabel = orig.get("sublabel")
        if not label or not text:
            continue
        start = None
        local_s, local_e = orig.get("start"), orig.get("end")
        if (
            local_s is not None
            and local_e is not None
            and 0 <= local_s < local_e <= len(source_text)
        ):
            slice_text = source_text[local_s:local_e]
            if slice_text == text or slice_text.lower() == text.lower():
                start = local_s
                text = slice_text
        if start is None:
            ref = local_s if local_s is not None else 0
            idxs = [m.start() for m in re.finditer(re.escape(text), source_text)]
            if not idxs:
                idxs = [m.start() for m in re.finditer(re.escape(text), source_text, re.IGNORECASE)]
            if idxs:
                start = min(idxs, key=lambda i: abs(i - ref))
                text = source_text[start : start + len(text)]
        if start is None:
            out = {"label": label, "text": text}
            if sublabel:
                out["sublabel"] = sublabel
            aligned.append(out)
            continue
        end = start + len(text)
        out = {
            "label": label,
            "text": source_text[start:end],
            "start": doc_offset + start,
            "end": doc_offset + end,
        }
        if sublabel:
            out["sublabel"] = sublabel
        aligned.append(out)
    return aligned


def locate_segment(doc_text, segment, search_from=0):
    idx = doc_text.find(segment, search_from)
    if idx < 0:
        idx = doc_text.find(segment)
    return 0 if idx < 0 else idx


def strip_tags_with_map(raw):
    out, idx, pos = [], [], 0
    for m in _ANY_TAG_RE.finditer(raw):
        out.append(raw[pos : m.start()])
        idx.extend(range(pos, m.start()))
        pos = m.end()
    out.append(raw[pos:])
    idx.extend(range(pos, len(raw)))
    return "".join(out), idx


def copy_end_in_response(response, segment, probe_len=40):
    seg = segment.rstrip()
    if not seg:
        return None
    probe = seg[-probe_len:]
    stripped, idx = strip_tags_with_map(response)
    found = stripped.find(probe, max(0, len(seg) // 2 - len(probe)))
    if found < 0:
        return None
    end = idx[found + len(probe) - 1] + 1
    m = _LEADING_CLOSE_RE.match(response, end)
    return m.end() if m else end


def truncate_after_copy(response, segment):
    end = copy_end_in_response(response, segment)
    if end is None:
        return response, False
    return response[:end], True


# --------------------------------------------------------------------------- post-filtering
_TITLE_RE = re.compile(
    r"^(dr\.?|pr\.?|m\.?|mme\.?|docteur|professeur|monsieur|madame|patient|patiente)$",
    re.IGNORECASE,
)
_MONTH_RE = re.compile(
    r"^(janvier|février|fevrier|mars|avril|mai|juin|juillet|"
    r"août|aout|septembre|octobre|novembre|décembre|decembre)$",
    re.IGNORECASE,
)
_CITY_BLOCKLIST = frozenset(
    {
        "domicile",
        "hopital",
        "hôpital",
        "service",
        "clinique",
        "ehpad",
        "chu",
        "proximite",
        "proximité",
        "region",
        "région",
    }
)
_SOCIAL_IDENTITY_BLOCKLIST = frozenset({"conduit", "autonome", "patient", "patiente"})


def normalize_entity_text(text):
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def dedupe_entities(entities):
    best, order = {}, []
    for e in entities:
        if e.get("start") is not None and e.get("end") is not None:
            key = (e.get("label", ""), e["start"], e["end"])
        else:
            key = (e.get("label", ""), normalize_entity_text(e.get("text", "")))
        if key not in best:
            order.append(key)
            best[key] = e
            continue
        if not best[key].get("sublabel") and e.get("sublabel"):
            best[key] = e
    return [best[k] for k in order]


def passes_heuristic_filters(entity):
    label = entity.get("label", "")
    text = entity.get("text", "")
    norm = normalize_entity_text(text)
    if label in ("FIRST_NAME", "LAST_NAME") and norm != "m" and _TITLE_RE.match(norm):
        return False
    if label == "PATIENT_BIRTHDATE":
        if re.search(r"\bans\b", text, re.IGNORECASE):
            return False
        if re.search(r"\b(min|kg|°)\b", text, re.IGNORECASE):
            return False
        if re.search(r"\b\d+\s*a\b", text, re.IGNORECASE):
            return False
        if _TITLE_RE.match(norm):
            return False
        if len(text) > 40:
            return False
    if label == "IDENTIFYING_DATE":
        if re.fullmatch(r"\d{1,2}", norm):
            return False
        if re.fullmatch(r"j\d+", norm, re.IGNORECASE):
            return False
        if _MONTH_RE.match(norm):
            return False
        if not re.search(r"\d", text) and not _MONTH_RE.search(text):
            return False
    if label == "CITY" and norm in _CITY_BLOCKLIST:
        return False
    if label == "PATIENT_SOCIAL_IDENTITY" and norm in _SOCIAL_IDENTITY_BLOCKLIST:
        return False
    return True


def filter_entities_post(entities, source_text):
    low = source_text.lower()
    return [
        e
        for e in entities
        if (e.get("text") or "").strip()
        and e["text"].lower() in low
        and passes_heuristic_filters(e)
    ]


# --------------------------------------------------------------------------- training target
def entities_to_xml(text, entities):
    """Text with XML tags around the entities: the target the model learns to write.
    entities: {start, end, label, role?} with offsets in `text`; overlapping entities are
    skipped (the longest is kept)."""
    occupied = [False] * len(text)
    spans = []
    for e in sorted(entities, key=lambda e: (-(e["end"] - e["start"]), e["start"])):
        s, t = e["start"], e["end"]
        if not (0 <= s < t <= len(text)) or e["label"] not in LABELS:
            continue
        if any(occupied[s:t]):
            continue
        role = e.get("role") if e["label"] in FAMILY else None
        spans.append((s, t, e["label"], role))
        for i in range(s, t):
            occupied[i] = True
    out = text
    for s, t, label, role in sorted(spans, reverse=True):
        open_tag = f'<{label} role="{role}">' if role else f"<{label}>"
        out = out[:s] + open_tag + text[s:t] + f"</{label}>" + out[t:]
    return out


def to_entities(raw):
    """Parsed entities ({label, start, end, sublabel?}) → {start, end, label, role?}."""
    out, seen = [], set()
    for e in raw:
        if e.get("start") is None or e.get("end") is None or e.get("label") not in LABELS:
            continue
        key = (int(e["start"]), int(e["end"]), e["label"])
        if key in seen:
            continue
        seen.add(key)
        item = {"start": key[0], "end": key[1], "label": key[2]}
        fam = FAMILY.get(e["label"])
        if fam and e.get("sublabel") in ALLOWED_ROLES[fam]:
            item["role"] = e["sublabel"]
        out.append(item)
    return sorted(out, key=lambda x: (x["start"], x["end"], x["label"]))


# --------------------------------------------------------------------------- model
def stop_token_ids(tokenizer):
    ids = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []
    unk = getattr(tokenizer, "unk_token_id", None)
    for t in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(t)
        if isinstance(tid, int) and tid >= 0 and tid != unk and tid not in ids:
            ids.append(tid)
    return ids


def chat_prompt(tokenizer, text, answer=None):
    """Chat-formatted prompt (system prompt + chunk), with the answer when training."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer})
    kwargs = {"tokenize": False, "add_generation_prompt": answer is None}
    try:
        return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def load_tokenizer(model_dir):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok


def load_model(model_dir, device=None):
    import torch
    from transformers import AutoModelForCausalLM

    cuda = (device or ("cuda" if torch.cuda.is_available() else "cpu")) == "cuda"
    dtype = (
        (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        if cuda
        else torch.float32
    )
    return AutoModelForCausalLM.from_pretrained(
        str(model_dir), dtype=dtype, device_map="auto" if cuda else None
    )


class Decoder:
    """Prediction with a loaded model (a merged model, or a model with a LoRA adapter)."""

    def __init__(self, model, tokenizer, batch_size=8):
        import torch

        self.torch = torch
        self.model = model
        self.tokenizer = tokenizer
        self.batch_size = max(1, batch_size)
        self.stop_ids = stop_token_ids(tokenizer)

    @classmethod
    def load(cls, model_dir=DEFAULT_MODEL, device=None, batch_size=8):
        model_dir = resolve_model(model_dir)
        model = load_model(model_dir, device)
        model.eval()
        return cls(model, load_tokenizer(model_dir), batch_size)

    def _n_tokens(self, text):
        return len(
            self.tokenizer.encode(chat_prompt(self.tokenizer, text), add_special_tokens=False)
        )

    def segments(self, text):
        segs = []
        for _, _, part in split_into_chunks_safe(text):
            if part:
                segs.extend(
                    _expand_segment_to_fit_input(
                        part, self._n_tokens, MAX_SEQ_LENGTH - MAX_NEW_TOKENS
                    )
                )
        return segs

    def _generate(self, segments):
        torch = self.torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        tok = self.tokenizer
        tok.padding_side = "left"
        prompts = [chat_prompt(tok, s) for s in segments]
        inputs = tok(prompts, return_tensors="pt", padding=True, truncation=False)
        inputs = inputs.to(self.model.device)
        prompt_len = inputs["input_ids"].shape[1]

        class CopyDone(StoppingCriteria):
            """Stops each sequence as soon as its chunk has been fully copied."""

            def __init__(self):
                self.done = None

            def __call__(self, input_ids, scores, **kwargs):
                if self.done is None:
                    self.done = torch.zeros(
                        input_ids.shape[0], dtype=torch.bool, device=input_ids.device
                    )
                n_new = input_ids.shape[1] - prompt_len
                if n_new > 0 and n_new % 16 == 0:
                    for i in range(input_ids.shape[0]):
                        if not self.done[i]:
                            txt = tok.decode(input_ids[i, prompt_len:], skip_special_tokens=True)
                            if copy_end_in_response(txt, segments[i]) is not None:
                                self.done[i] = True
                return self.done.clone()

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tok.pad_token_id,
                eos_token_id=self.stop_ids,
                stopping_criteria=StoppingCriteriaList([CopyDone()]),
            )
        stop_set = set(self.stop_ids)
        responses = []
        for i, out in enumerate(outputs):
            gen = out[prompt_len:].tolist()
            stop_at = next((j for j, t in enumerate(gen) if t in stop_set), None)
            if stop_at is not None:
                gen = gen[:stop_at]
            resp = tok.decode(gen, skip_special_tokens=True)
            responses.append(truncate_after_copy(resp, segments[i])[0])
        return responses

    def _generate_safe(self, segments):
        """Whole batch, then halves when the GPU runs out of memory."""
        try:
            return self._generate(segments)
        except self.torch.cuda.OutOfMemoryError:
            self.torch.cuda.empty_cache()
            if len(segments) == 1:
                raise
            mid = len(segments) // 2
            return self._generate_safe(segments[:mid]) + self._generate_safe(segments[mid:])

    def predict(self, texts, progress=True):
        """texts → list of entity lists [{start, end, label, role?}]."""
        self.model.eval()
        plans, jobs = [], []
        for di, text in enumerate(texts):
            segs = self.segments(text) if text and text.strip() else []
            plans.append((text or "", segs))
            jobs.extend((di, si) for si in range(len(segs)))
        # batches of chunks of similar length (less padding)
        jobs.sort(key=lambda j: len(plans[j[0]][1][j[1]]), reverse=True)
        results = [[None] * len(segs) for _, segs in plans]
        for k in range(0, len(jobs), self.batch_size):
            batch = jobs[k : k + self.batch_size]
            outs = self._generate_safe([plans[di][1][si] for di, si in batch])
            for (di, si), resp in zip(batch, outs):
                results[di][si] = resp
            if progress:
                print(f"  chunks {min(k + self.batch_size, len(jobs))}/{len(jobs)}", flush=True)
        preds = []
        for (text, segs), resps in zip(plans, results):
            ents, search_from = [], 0
            for seg, resp in zip(segs, resps):
                offset = locate_segment(text, seg, search_from)
                search_from = max(search_from, offset + 1)
                pred = dedupe_entities(extract_entities_from_xml(strip_thinking(resp or "")))
                pred = align_xml_entities_to_source(pred, seg, offset)
                ents.extend(filter_entities_post(pred, seg))
            preds.append(to_entities(dedupe_entities(ents)))
        return preds
