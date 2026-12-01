# PARTAGES-CU1: LLM decoder for the pseudonymization of French clinical reports

Given a French clinical report, this model finds the **identifying entities** it contains (names,
dates, addresses, phone numbers, identifiers…) and gives a **role** to every person, location and
contact detail: does it refer to the **patient**, to a **carer** (healthcare staff), to the
**hospital** or to **someone else**? A fine-tuned 8-billion-parameter model (Qwen3-8B, adapted to
French clinical text) copies the report and wraps each entity in an XML tag. It was developed in
the PARTAGES project (use case 1, pseudonymization). The model is released on the Hugging Face Hub:
**[`PARTAGES-CU1/CU1-PARTAGES-Qwen3-8B-XML-Roles`](https://huggingface.co/PARTAGES-CU1/CU1-PARTAGES-Qwen3-8B-XML-Roles)**.

This repository holds the scripts to **run** the model, **evaluate** it on your own annotated
reports, and **fine-tune** it on them (LoRA).

**In short**

- **For:** detecting identifying entities and their role, to help pseudonymize clinical reports.
  **Not for:** releasing pseudonymized documents without human review (no detection is exhaustive).
- **How:** the model copies the report with XML tags,
  `Monsieur <FIRST_NAME role="Patient">Jean</FIRST_NAME> …`; the tags are then turned into
  character offsets in the original text. An entity the model did not copy exactly is dropped:
  the model cannot invent an entity absent from the text.
- **Runs locally** with [transformers](https://github.com/huggingface/transformers): no text leaves
  your infrastructure. The model was trained without any real patient data.
- **Hardware:** one GPU with at least 24 GB of memory for inference, 48 GB for fine-tuning with
  the default settings (16.4 GB of weights in bf16).
- **Can be fine-tuned on your own annotated reports** with `scripts/finetune.py` (LoRA, one GPU).

## Quick start

| Step | What you do | Section |
|---|---|---|
| 1 | Request access to the model, install the repository | [Installation](#1-installation) |
| 2 | Export your annotated reports from INCEpTION (UIMA CAS JSON) and check them | [Input data](#2-input-data) |
| 3 | Run the released model on held-out annotated reports: your baseline | [Running and evaluating](#3-running-and-evaluating-the-model) |
| 4 | Fine-tune it on your other annotated reports | [Fine-tuning](#4-fine-tuning-on-your-reports) |
| 5 | Compare before / after on the same held-out reports, then use the better model | [Running and evaluating](#3-running-and-evaluating-the-model) |

```bash
python -m scripts.check_data --data my_annotations/
python -m scripts.evaluate   --data my_test_set/ --output outputs/eval_released.json
python -m scripts.finetune   --train my_annotations/ --output models/my-model
python -m scripts.evaluate   --data my_test_set/ --model models/my-model --output outputs/eval_finetuned.json
```

## 1. Installation

**Hardware.** The model has 8 billion parameters (16.4 GB of weights in bf16).

- **Inference only** (`predict.py`, `evaluate.py`): one NVIDIA GPU with at least 24 GB of memory,
  e.g. L4, A10, RTX 3090/4090 or larger (about 19 GB used with the default `--batch-size 8`; lower
  it if out of memory). Measured on one A100 80 GB: about 25 s per report of about 700 words; time
  grows with the length of the report. A CPU is far too slow for real use.
- **Fine-tuning:** one GPU with at least 48 GB of memory with the default settings (LoRA on bf16
  weights, gradient checkpointing): the measured peak is 47.6 GB on one A100 80 GB. With a 40 GB
  GPU, set `batch_size: 1` and `gradient_accumulation: 8` (see
  [Changing the fine-tuning settings](#changing-the-fine-tuning-settings)).

**Software.** Python 3.12 and [uv](https://docs.astral.sh/uv/). The versions are those of the CU1
evaluation image (transformers 5.12, peft 0.21, accelerate 1.13, torch 2.10), pinned in `uv.lock`.
Pick the PyTorch build that matches your GPU driver (`nvidia-smi`, top right "CUDA Version": take
the highest `cuXXX` not above it), then activate the environment:

```bash
git clone https://github.com/aphp-datascience/partages-cu1-decoder.git
cd partages-cu1-decoder
uv sync --extra cu128    # or cu126 (cpu: tests only)
source .venv/bin/activate
```

The commands below use `python` from this activated environment. Do not use `uv run` without
the same `--extra`: uv would reinstall the default PyTorch build.

**Model.** The Hub repository is private for now: ask the CU1 team for access, then log in and
download it once (16 GB):

```bash
hf auth login
hf download PARTAGES-CU1/CU1-PARTAGES-Qwen3-8B-XML-Roles \
    --local-dir models/CU1-PARTAGES-Qwen3-8B-XML-Roles
```

`models/CU1-PARTAGES-Qwen3-8B-XML-Roles` is the default `--model` of every script; if it is
missing and you are logged in, the scripts download it there themselves. On a server without
internet access, download on another machine and copy the folder over. All commands below are run
from the repository root.

**Try it on the examples.** `examples/` holds four invented reports (every name, place and
number is fictitious), in the three input formats. Run the whole workflow on them to check the
installation before using your own data (a GPU is needed):

```bash
python -m scripts.check_data --data examples/cas/
python -m scripts.predict    --data examples/txt/ --output outputs/predictions.jsonl
python -m scripts.evaluate   --data examples/cas/
python -m scripts.finetune   --train examples/reports.jsonl --dev examples/cas/ \
    --output outputs/test_model --epochs 1
```

Four reports are far too few for a real fine-tuning: this only checks that everything runs.

## 2. Input data

The scripts read three formats:

| Format | Use | Content |
|---|---|---|
| Folder of **UIMA CAS JSON** files | evaluate, fine-tune (and predict) | one file per report, as exported by INCEpTION; the **same format as the CU1 evaluation references** |
| Folder of **`.txt`** files | predict | one report per file, UTF-8 |
| **JSONL** file | all | one report per line, see below |

**CAS JSON.** The text is the `sofaString`. Each entity is an annotation of type
`webanno.custom.EntiteAnonymisation` with:

- `begin`, `end`: character offsets in the text;
- `Categorie`: one of the 16 entity types below;
- `RolePER`, `RoleLOC` or `RoleNUM`: the role, for persons, locations and contact details.

**JSONL**, one report per line (`sublabel` is accepted instead of `role`); see
`examples/reports.jsonl` and, for the CAS format, `examples/cas/`:

```json
{"id": "CU1_0001", "text": "Monsieur Jean DUPONT, né le 03/06/1958…", "entities": [
  {"start": 9, "end": 13, "label": "FIRST_NAME", "role": "Patient"},
  {"start": 14, "end": 20, "label": "LAST_NAME", "role": "Patient"},
  {"start": 28, "end": 38, "label": "PATIENT_BIRTHDATE"}]}
```

**Entity types and roles**

| Group | Entity types | Role (field) |
|---|---|---|
| Persons | `FIRST_NAME`, `LAST_NAME` | `Patient`, `Carer`, `Other` (`RolePER`) |
| Locations | `ADDRESS`, `CITY`, `COUNTRY`, `ZIPCODE` | `Patient`, `Hospital`, `Other` (`RoleLOC`) |
| Contact details | `PHONE_NUMBER`, `EMAIL_ADDRESS` | `Patient`, `Carer`, `Hospital`, `Other` (`RoleNUM`) |
| Dates | `PATIENT_BIRTHDATE`, `IDENTIFYING_DATE`, `UNIDENTIFYING_DATE` | — |
| Patient attributes | `PATIENT_SOCIAL_IDENTITY`, `PATIENT_NATIONALITY`, `FAMILY_STATUS` | — |
| Other identifiers | `IDENTIFYING_CODE`, `URL` | — |

`Carer` covers healthcare staff. A phone number, address or e-mail attached to a structure
(switchboard, secretariat, fax, department, home hospitalisation unit, letterhead) is `Hospital`;
a carer's personal number is `Carer`. Clock times are never annotated; dates of laws, guidelines
or protocols are `UNIDENTIFYING_DATE`.

**Check your data** before anything else (counts only, no text is printed):

```bash
python -m scripts.check_data --data my_annotations/
```

It reports the number of reports, words, entities per type and roles, and the entities it had
to drop (unknown type, offsets outside the text, duplicates, role not allowed for the type).

## 3. Running and evaluating the model

**Predict:**

```bash
python -m scripts.predict --data my_reports/ --output outputs/predictions.jsonl --cas-dir outputs/cas/
```

`predictions.jsonl` has one line per report: `{"id", "entities": [{start, end, label, text,
role}]}`. With `--cas-dir`, one CAS JSON file per report is also written, to review the
predictions in INCEpTION. Add `--model` to use another model, `--batch-size 4` if the GPU runs
out of memory.

**Evaluate** on annotated reports:

```bash
python -m scripts.evaluate --data my_test_set/ --output outputs/eval.json
# another model, e.g. after fine-tuning
python -m scripts.evaluate --data my_test_set/ --model models/my-model --output outputs/eval_finetuned.json
# or score an existing prediction file
python -m scripts.evaluate --predictions outputs/predictions.jsonl --data my_test_set/
```

Metrics, micro-averaged over all entities:

- **entity F1**: the entity is found with the right type;
- **joint F1**: the entity is found with the right type and, for persons, locations and contact
  details, the right role;
- **role F1, end to end**: among role-bearing entities, found with the right role;
- **role accuracy on matched entities**: among role-bearing gold entities that were found, share
  with the right role; **on all gold entities**: same, a missed entity counting as wrong.

Each metric is given twice: with **strict** matching (same offsets) and with **overlap** matching
(character Dice >= 0.8, as in the CU1 Codabench scoring). Per-type scores and the most frequent
role confusions are printed too. Only aggregated metrics are written.

## 4. Fine-tuning on your reports

```bash
python -m scripts.check_data --data my_annotations/
python -m scripts.finetune --train my_annotations/ --output models/my-model
```

What it does:

1. splits your annotated reports into train and dev (15 % for dev by default; or pass your own
   dev set with `--dev`);
2. builds the training examples exactly as for the released model: each report is split into
   chunks of 1,500 characters (300 of overlap), and one example is "system prompt + chunk → the
   chunk copied with XML tags around its entities"; the loss is computed on the answer only;
3. measures the starting model on dev (generation);
4. trains a **LoRA adapter** on top of the starting model, saved after each epoch;
5. measures every epoch on dev and keeps the best one (entity F1, then joint F1), **or the
   starting model if no epoch is better**: on your dev set, the fine-tuned model is never worse
   than the starting one;
6. merges the chosen adapter into the weights.

`models/my-model` is a full model with the same layout as the downloaded one (no adapter to
manage): it works with `scripts/predict.py` and `scripts/evaluate.py`, and can be fine-tuned
again. A summary (data counts, settings, dev metrics of the starting model, of every epoch and of
the kept model, no text) is written to `models/my-model/finetune_report.json`.

**Evaluate on a separate test set.** The dev set chooses the epoch, so its scores are slightly
optimistic. Keep reports that are used neither for training nor for dev, and compare the starting
and fine-tuned models on them with `scripts/evaluate.py`.

**How much data?** A few dozen annotated reports already adapt the model to your document
formats (letterheads, signature blocks, contact details); a few hundred are better. Annotate with
the CU1 annotation guide: same entity types and same conventions as above.

**Disk.** The output model takes 16.4 GB. During training, the adapter of each epoch is saved in
a temporary folder next to `--output` (`_<name>_training`, small), deleted at the end.

**Time.** Measured on one A100 80 GB with the default settings, for 100 training reports (303
chunks) and 30 dev reports of about 700 words: training 8 min for 3 epochs (about 0.5 s per chunk
and per epoch), and about 13 min per dev evaluation (starting model, then each epoch), so 1 h in
total. The dev evaluations generate the whole dev set four times: keep the dev set to a few dozen
reports. For reference, our own training of the released model (11,728 chunks, 3 epochs, with the
Unsloth library) took 2.5 hours.

### Changing the fine-tuning settings

The settings are in [`configs/finetune.yml`](configs/finetune.yml); the defaults are those used
to train the released model. Edit the file, or copy it and pass the copy with
`--config configs/my_settings.yml`. The main settings can also be overridden on the command line,
with dashes instead of underscores (e.g. `--epochs 2`). The settings actually used are printed
at the start and saved in `finetune_report.json`.

| Setting (`--option`) | Default | Meaning |
|---|---|---|
| `dev_ratio` | 0.15 | share of `--train` held out as dev when `--dev` is not given |
| `seed` | 42 | train/dev split, LoRA initialisation, shuffling |
| `device` | auto | `cuda` (default when available) or `cpu` |
| `lora.r` / `lora.alpha` (`--lora-r`, `--lora-alpha`) | 16 / 16 | LoRA rank and scaling |
| `lora.dropout` | 0.0 | LoRA dropout |
| `lora.target_modules` | all attention and MLP projections | layers adapted by LoRA |
| `epochs` | 3 | epochs (an adapter is saved after each; the best on dev is kept) |
| `batch_size` | 2 | chunks per step; set 1 if the GPU runs out of memory |
| `gradient_accumulation` | 4 | effective batch = `batch_size` x `gradient_accumulation` |
| `lr` | 2e-4 | learning rate (cosine schedule) |
| `warmup_ratio` | 0.1 | warmup share of the training steps |
| `gradient_checkpointing` | true | saves GPU memory, slower |
| `eval_batch_size` | 8 | chunks generated together during the dev evaluations |

The paths are always given on the command line: `--model` (default
`models/CU1-PARTAGES-Qwen3-8B-XML-Roles`), `--train`, `--dev` (optional) and `--output`.

## Model and training

### How the decoder works

- **Base model:** [`HealthDataHub/PARTAGES-Qwen3-8B-PDAPT-SLERP`](https://huggingface.co/HealthDataHub/PARTAGES-Qwen3-8B-PDAPT-SLERP)
  (Qwen3-8B adapted to French clinical text), fine-tuned with LoRA; the adapter is merged into
  the weights.
- **Prompt:** a fixed system prompt (in `src/model.py`, identical to training: do not change it)
  lists the 16 entity types and the roles allowed for each group; the chunk of the report is the
  user message. Qwen3's "thinking" mode is off.
- **Generation:** chunks of 1,500 characters (300 of overlap, cut at line breaks or sentence ends,
  never inside an e-mail, a phone number or a date), prompts of at most 3,072 tokens, greedy
  decoding, at most 1,024 new tokens, stopped as soon as the chunk has been fully copied.
- **Post-processing:** the XML tags are parsed and each entity is aligned onto the source text; an
  entity that cannot be found in the text is dropped; obvious false positives (titles such as
  "Dr" tagged as names, durations tagged as dates…) are filtered; duplicates between overlapping
  chunks are removed.

### Training data

No real patient data was used for training.

| Training data | Reports | Entities | Entities with a role |
|---|---:|---:|---:|
| [PARHAF](https://huggingface.co/datasets/HealthDataHub/PARHAF-pseudo-annotated) train: reports of fictitious patients written by physicians, annotated by hand | 408 | 5,514 | 2,036 |
| Synthetic full reports (PARHAF style), generated by an LLM, then annotated and audited | 96 | 2,374 | 1,104 |
| Synthetic short excerpts (headers, signatures, identity and contact blocks, eds-pseudo template style), generated by an LLM, then annotated and audited | 8,295 | 68,063 | 48,928 |
| Hard cases generated from templates (rare formats, ambiguous contexts), repeated 3 times | 504 | 888 | 456 |
| **Total** (hard cases counted 3 times) | **10,311** | **78,615** | **53,436** |

Split into chunks, these reports give 11,728 training examples. The PARHAF dev set (101 reports)
is not used for training; it selects the checkpoint.

### Training parameters

LoRA (rank 16, alpha 16, all attention and MLP projections), 3 epochs, learning rate 2e-4 (10 %
warmup, cosine decay), effective batch of 8 chunks, sequences of at most 4,096 tokens, bf16;
checkpoint chosen on the entity F1 of PARHAF dev (end of epoch 2). The released model was trained
with Unsloth and TRL; `scripts/finetune.py` reproduces the same examples, loss masking and
settings with transformers + peft.

## Results (before any fine-tuning on real hospital data)

Micro-averaged scores with **strict** matching (same offsets and type), measured with the
released model.

| Test set | Entity F1 (P / R) | Joint F1 | Role F1 (end to end) |
|---|---|---:|---:|
| PARHAF dev: 101 fictitious reports, 1,374 entities, 16 types | 0.891 (0.893 / 0.888) | 0.889 | 0.960 |
| AP-HP internal test set: 150 real reports, 3,995 entities, 15 types | 0.915 (0.926 / 0.904) | 0.813 | 0.763 |

- **PARHAF dev** was not used for training, but it was used to select the checkpoint, so its
  scores are slightly optimistic. It contains few contact details and almost no `Hospital` role.
- The **AP-HP internal test set** was never used for any choice. Its reports are real (AP-HP
  clinical data warehouse); only aggregated metrics leave the secure environment. It has no
  `FAMILY_STATUS` annotation, hence 15 types.
- Entity detection is good on real reports, but **roles are much harder on real reports**
  (end-to-end role F1 0.76 against 0.96): letterheads, home hospitalisation blocks and department
  phone numbers vary from one hospital to another. This is what fine-tuning on your own reports
  should improve first.

## Limitations

- **Not exhaustive:** a missed entity stays in clear text. Review the output before sharing data.
- **Entity types not covered:** names of hospitals or departments, ages, clock times, room
  numbers, identifiers that are not hospital codes.
- **Roles of structure contact details** (switchboard, fax, secretariat) are less reliable: they
  were annotated inconsistently in part of the training data.
- **Roles depend on writing conventions** (letterheads, signature blocks, department contact
  details), which vary between hospitals.
- **Long reports are processed in chunks:** an entity cut by a chunk boundary may be truncated or
  missed (the 300-character overlap limits this).
- **Trained on fictitious or synthetic texts:** expect a domain gap on real reports, especially
  for formats that are rare in the training data.
- **Plain French text only:** PDFs, images or scanned documents must be converted to text first.

## Repository layout

```
src/
  schema.py        entity types, role groups and allowed roles
  data.py          reading CAS JSON / .txt / JSONL, writing JSONL and CAS JSON
  model.py         prompt, chunking, generation, XML parsing and alignment, post-filtering
  metrics.py       strict and overlap matching, entity / joint / role metrics
  train.py         LoRA fine-tuning (used by scripts/finetune.py)
configs/
  finetune.yml     fine-tuning settings
examples/          four invented reports: cas/ (CAS JSON), txt/, reports.jsonl
scripts/
  check_data.py    counts and warnings on your data
  predict.py       predictions as JSONL (and CAS JSON)
  evaluate.py      metrics on annotated reports
  finetune.py      LoRA fine-tuning on your reports
pyproject.toml, uv.lock   pinned environment
```

`models/`, `data/` and `outputs/` are ignored by git: patient data and models never go into the
repository.

## License

Code under the Apache-2.0 license (see `LICENSE`). The model weights are distributed separately on
the Hugging Face Hub, with the license of their base model (`Qwen/Qwen3-8B`, Apache-2.0, adapted
in `HealthDataHub/PARTAGES-Qwen3-8B-PDAPT-SLERP`).
