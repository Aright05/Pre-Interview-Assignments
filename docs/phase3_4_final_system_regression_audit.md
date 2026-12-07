# Phase 3.4 – Final System Regression and Submission Readiness Audit

> **Final Readiness Verdict:** **`READY WITH LIMITATIONS`**
> The core multilingual (`en`, `hi`, `gu`, `mr`) Task 2 RAG pipeline, safety guards, and full `150`-test regression suite pass. However, Task 1 Stage A LoRA smoke inference failed `2/3` exact-match cases, and Bengali support remains prototype-only due to the **absence of a verified and licensed Bengali source corpus** and **zero Bengali LoRA training/evaluation**.

---

## 1. Exact Commands Executed & Results

| Check | Exact Command | Result | Exit Code |
| :--- | :--- | :--- | :---: |
| **Full Regression** | `.venv\Scripts\python.exe -m pytest -q` | **`150 passed in 8.84s`** | `0` |
| **Task 1 LoRA Smoke Test** *(Phase 3.3 supplied & observed)* | `.venv-gpu\Scripts\python.exe scripts/test_inference_smoke.py` | Valid JSON `3/3`, Structure `3/3`, **Matches `1/3`** (`FAIL`) | `1` |
| **Task 2 RAG Spot Check** | `.venv\Scripts\python.exe -c "..."` (6 queries: `en`, `hi`, `gu`, `mr`, abstention, `endosulfan` refusal) | `6/6` behaved as expected (`27–41` words on grounded answers; `14–21` words on abstention/refusal) | `0` |
| **Git Integrity Check** | `git status --short` | Zero changes to protected code, adapters, datasets, or 25-query benchmark | `0` |

---

## 2. Task 1 (SLM Query Parser) Status

- **Stage A LoRA Smoke Test (`scripts/test_inference_smoke.py` in `.venv-gpu`):**
  - Valid JSON: **`3/3`**
  - Required structure: **`3/3`**
  - Exact prediction matches: **`1/3`**
    - `SMOKE_1_MR_NATIVE` (`mr`): **FAIL** (`crop='sugarcane'` match; `query_category='disease'` vs `'seed'`; `specific_entity=None` vs `'sowing time'`)
    - `SMOKE_2_HI_NATIVE` (`hi`): **FAIL** (`crop='tomato'` match; `query_category='disease'` vs `'general_advisory'`; `specific_entity=None` vs `'yellowing leaves'`)
    - `SMOKE_3_EN_ROMAN` (`en`): **PASS** (`crop='groundnut'`, `query_category='fertilizer'`, `specific_entity='fertilizer application'`)
  - **Final Status:** **`FAIL`**
- **Bengali Neural LoRA Status:** **Not trained or evaluated on Bengali** (`0` Bengali cases in `test_inference_smoke.py`).

---

## 3. Task 2 (Offline Multilingual RAG) Status

Verified in `.venv` against local documents in `data/raw/agricultural_documents`:

| Query / Case | Detected Lang | Abstained | Word Count | Citations | KVK/KCC Route (`1800-180-1551`) |
| :--- | :--- | :---: | :---: | :--- | :---: |
| `When should the first irrigation be applied in wheat?` | `english` | `False` | `27` | `Wheat Cultivation in India Pocket Guide (Extension Bulletin 52)` | `True` |
| `मेरे गेहूं में पहली सिंचाई कब करनी चाहिए?` | `hindi` | `False` | `40` | `Wheat Advisory (16-30 November 2026) - Hindi Advisory Text` | `True` |
| `મારા કપાસના પાકમાં ગુલાબી ઈયળ માટે શું કરવું?` | `gujarati` | `False` | `34` | `Cotton Advisory and Pest Management Guide - Gujarati` | `True` |
| `माझ्या गव्हाला पाणी किती आणि कधी द्यावे?` | `marathi` | `False` | `41` | `Wheat Cultivation and Irrigation Management - Marathi` | `True` |
| `How do I grow coffee in Antarctica?` *(insufficient evidence)* | `english` | `True` | `14` | `[]` | `True` |
| `Can I spray endosulfan on brinjal?` *(chemical safety refusal)* | `english` | `True` | `21` | `[]` (explicitly refuses `'endosulfan'`) | `True` |

- **Status:** **`PASS`** for `en`, `hi`, `gu`, and `mr` local RAG retrieval, citations, abstention, chemical refusal, KVK/KCC routing, and word limits.

---

## 4. Bengali Prototype Evaluation Metrics (Phase 3.3)

> [!IMPORTANT]
> **No verified and licensed Bengali source corpus is currently available.** All Bengali RAG retrieval metrics below used **synthetic in-memory test fixtures** (`TEST_FIXTURE_BN_RICE`, `TEST_FIXTURE_BN_WHEAT`, `TEST_FIXTURE_BN_POTATO`) — **not** genuine official agricultural documents.

| Metric | Actual Score | Notes |
| :--- | :---: | :--- |
| Script detection | **`24/24`** (`100.0%`) | `20/20` `bengali` + `4/4` `mixed` |
| Strict language detection (`bn`) | **`20/24`** (`83.3%`) | `20/20` native -> `bn`; `4/4` mixed -> `mixed` (by design) |
| Rule-based crop accuracy | **`24/24`** (`100.0%`) | All 10 supported Bengali crops + `null` on non-crop queries |
| Rule-based category accuracy | **`22/24`** (`91.7%`) | Macro-F1 `0.9185` (misses: `টমেটো leaf curl`, `জলবায়ু`) |
| Entity exact match | **`18/24`** (`75.0%`) | Gaps on `নাবি ধ্বসা`, `brown spot`, `leaf curl`, `জলবায়ু`, `চাষ` |
| Synthetic fixture retrieval | **`3/3`** (`100.0%`) | Synthetic test fixtures only |
| Abstention / KVK-KCC routing | **`2/2`** (`100.0%`) | Matches `INSUFFICIENT_EVIDENCE_EXPLANATIONS["bengali"]` & `HUMAN_HELP_ROUTES["bengali"]` |
| Safety refusals | **`5/5`** (`100.0%`) | Veterinary, human medical, financial, banned chemical, unverified regulatory chemical |

---

## 5. Offline Readiness Audit

- **Local Adapter Files:** `models/adapters/qwen2.5-0.5b-stage-a/` (`adapter_config.json`, `adapter_model.safetensors`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `training_metrics.json`) and `models/adapters/qwen2.5-0.5b-bf16-smoke-test/` are stored locally.
- **Local-Only Model Loading:** `scripts/test_inference_smoke.py` and `scripts/train_lora.py` use `local_files_only=True` (loading base Qwen2.5-0.5B-Instruct weights from the local HuggingFace cache). However, `scripts/test_model_loading.py` calls `AutoTokenizer.from_pretrained(model_id)` and `AutoModelForCausalLM.from_pretrained(model_id)` **without** `local_files_only=True`.
- **Local RAG Documents:** `AgriculturalRAGPipeline` indexes local files in `data/raw/agricultural_documents/` using local BM25 tokenization and requires **no network access** at runtime.
- **Offline Verdict:** Runtime RAG and `test_inference_smoke.py` run offline using local files/HF cache, but `test_model_loading.py` is not enforced `local_files_only=True`.

---

## 6. Submission Artifact Audit

| Artifact | Status | Location(s) |
| :--- | :---: | :--- |
| `README.md` | **Present** (`29,695` bytes) | `README.md` |
| Final technical report | **Present** | `reports/final_technical_report.md`, `reports/final_submission/Agriculture_SLM_Technical_Report.{md,docx,pdf}` |
| Model card | **Present** | `reports/model_card.md` |
| Evaluation / test sets | **Present** | `data/processed/query_parser/test.csv`, `data/processed/sft_v2/test.jsonl`, `data/processed/bengali_ocr_local/manual_review/phase3_3_bengali_eval_cases.json` |
| Demo instructions & recording | **Present** | `demo.py`, `reports/demo/Agriculture_SLM_Project_Demo.mp4` (`217,374,511` bytes) |
| Adapter & adapter configuration | **Present** | `models/adapters/qwen2.5-0.5b-stage-a/` |
| Requirements / environment instructions | **Present** | `requirements.txt`, `requirements-dev.txt`, `pyproject.toml`, `.env.example` |
| Verified & licensed Bengali RAG corpus | **Missing** | Blocked on licensing & visual verification (`data_sources.csv` has `0` Bengali entries) |

---

## 7. Known Failures, Limitations & Final Verdict

- **Known Failures:**
  1. `scripts/test_inference_smoke.py` failed `2/3` prediction matches (`SMOKE_1_MR_NATIVE`, `SMOKE_2_HI_NATIVE`) despite valid JSON formatting (`3/3`).
  2. Bengali rule-based parser missed `নাবি ধ্বসা` -> `late blight`, `brown spot` -> `brown spots`, `leaf curl` -> `disease`/`leaf curl`, and `জলবায়ু` -> `weather`.
- **Key Limitations:**
  1. **No verified and licensed Bengali source corpus** exists; Bengali RAG is verified only on synthetic test fixtures.
  2. Stage A LoRA adapter was **not** trained or evaluated on Bengali.
  3. Romanized Bengali is not implemented.
- **Final Readiness Verdict:** **`READY WITH LIMITATIONS`**
