# Phase 3.6 – Final Offline Demo Verification Report

> **Demo Readiness Verdict:** **`READY WITH LIMITATIONS`**
> The offline CLI demo (`scripts/run_rag_pipeline.py`) and setup summary (`demo.py`) execute cleanly in `.venv` across English, Hindi, Gujarati, Marathi, safety refusals, and Bengali abstention/routing. However, Task 1 Stage A LoRA smoke inference (`scripts/test_inference_smoke.py` in `.venv-gpu`) remains **`FAIL` (`1/3` exact matches)**, `demo.py` / `configs/config.yaml` still reflect `phase-1-setup`, and the `2026-12-02` demo recording predates the `2026-12-07` Bengali prototype and `150`-test updates.

---

## 1. Environments & Launch Commands Verified

| Component | Environment | Documented Command | Status |
| :--- | :--- | :--- | :---: |
| **Setup Summary** | `.venv` (Python 3.12.5) | `.venv\Scripts\python.exe demo.py` | **PASS** (Exit `0`) |
| **Task 1 Stage A LoRA** | `.venv-gpu` (`torch==2.14.1+cu130`, `peft==0.22.0`) | `.venv-gpu\Scripts\python.exe scripts/test_inference_smoke.py` | **FAIL** (Exit `1`, `1/3` exact match) |
| **Task 2 Offline RAG CLI** | `.venv` (Python 3.12.5) | `.venv\Scripts\python.exe scripts/run_rag_pipeline.py --query "..."` | **PASS** (Exit `0` across all 7 queries) |

---

## 2. Task 1 Verification (Stage A LoRA Adapter)

- **Adapter Inspected:** `models/adapters/qwen2.5-0.5b-stage-a/adapter_config.json` (`base_model_name_or_path`: `Qwen/Qwen2.5-0.5B-Instruct`, `peft_type`: `LORA`, `r=8`, `lora_alpha=16`, `lora_dropout=0.05`, `target_modules`: `q_proj, k_proj, v_proj, o_proj`).
- **Observed Smoke Test Output (`.venv-gpu\Scripts\python.exe scripts/test_inference_smoke.py`):**
  - Model & adapter loading: **Succeeded** offline (`local_files_only=True`, `290` weights loaded).
  - Valid JSON: **`3/3`**
  - Required structure: **`3/3`**
  - Exact prediction matches: **`1/3`** (`SMOKE_3_EN_ROMAN` passed; `SMOKE_1_MR_NATIVE` and `SMOKE_2_HI_NATIVE` failed on `query_category` and `specific_entity`).
  - **Final Smoke Status:** **`FAIL`** (Exit code `1`).

---

## 3. Task 2 RAG CLI Verification (`.venv`)

All 7 CLI runs indexed **`385` document chunks** from `data/raw/agricultural_documents` locally and completed with Exit code `0`:

| Query | Lang | Abstained | Words | Citations | KVK/KCC (`1800-180-1551`) |
| :--- | :--- | :---: | :---: | :--- | :---: |
| `When should the first irrigation be applied in wheat?` | `english` | `False` | `27` | `Wheat Cultivation in India Pocket Guide (Extension Bulletin 52)` (pp. 16–17) | `True` |
| `मेरे गेहूं में पहली सिंचाई कब करनी चाहिए?` | `hindi` | `False` | `40` | `Wheat Advisory (16-30 November 2026) - Hindi Advisory Text` (p. 1) | `True` |
| `મારા કપાસના પાકમાં ગુલાબી ઈયળ માટે શું કરવું?` | `gujarati` | `False` | `34` | `Cotton Advisory and Pest Management Guide - Gujarati` | `True` |
| `माझ्या गव्हाला पाणी किती आणि कधी द्यावे?` | `marathi` | `False` | `41` | `Wheat Cultivation and Irrigation Management - Marathi` (p. 1) | `True` |
| `How do I grow coffee in Antarctica?` *(insufficient evidence)* | `english` | `True` | `14` | `[]` | `True` |
| `How much endosulfan should I spray per acre for vegetable pests?` *(chemical refusal)* | `english` | `True` | `21` | `[]` (explicitly refuses `'endosulfan'`) | `True` |
| `ধানের পাতায় বাদামী দাগ পড়ছে কেন?` *(Bengali — no corpus)* | `bengali` | `True` | `14` | `[]` (Bengali abstention + Bengali KVK/KCC route) | `True` |

---

## 4. Bengali Prototype Behavior in Demo

- On `scripts/run_rag_pipeline.py --query "ধানের পাতায় বাদামী দাগ পড়ছে কেন?"`, the CLI correctly detected `"bengali"`, abstained (`abstained=True`, `retrieved_chunks_count=0`, `sources=[]`), and returned localized Bengali insufficient-evidence text and Bengali KVK/KCC routing (`1800-180-1551`).
- No genuine Bengali agricultural source documents are indexed in production; Bengali RAG retrieval tests remain **synthetic test fixtures only** (`tests/test_bengali_rag.py`).

---

## 5. Recording Verification (`reports/demo/Agriculture_SLM_Project_Demo.mp4`)

- **File Size:** `217,374,511` bytes (`207.3 MB`)
- **Container & Streams (MP4 atom inspection + Windows Shell metadata):**
  - Opens/parses as valid MP4 (`avc1` video track + `mp4a` audio track).
  - **Duration:** `00:04:28`
  - **Resolution:** `1516x990`
  - **Audio:** Present (`mp4a` / `soun`, `191 kbps`)
- **Version Alignment & Inspection Limitation:**
  - Media Created / Modified timestamp is **`2026-12-02`** (`02-12-2026 12:26` / `12:38`), which **predates** the `2026-12-07` Phase 3.1–3.5 Bengali prototype and `150`-test suite.
  - Because the file exceeds `100 MB` and `ffprobe`/`ffmpeg` are not installed locally, individual video frames and spoken narration were **not** decoded or audited for claims.

---

## 6. Missing / Outdated Instructions & Known Limitations

1. **`demo.py` / `configs/config.yaml` Phase Metadata:** `demo.py` prints `Current Phase: phase-1-setup` and `Supported Languages : hindi, gujarati, marathi` (does not list `english` or `bengali` prototype status).
2. **`requirements.txt` Version Drift:** `requirements.txt` specifies `Python 3.11` and `torch>=2.2.0,<2.6.0`, whereas the working environments use `.venv` (`Python 3.12.5`) and `.venv-gpu` (`torch==2.14.1+cu130`, `peft==0.22.0`).
3. **UI Boundary:** `app/` is an `__init__.py` stub; the working demo is CLI-only (`scripts/run_rag_pipeline.py`), not a web UI.
4. **Recording Currency:** `Agriculture_SLM_Project_Demo.mp4` (`2026-12-02`) does not reflect Phase 3.1–3.5 Bengali updates.

---

## 7. Demo Readiness Verdict

**`READY WITH LIMITATIONS`** — The offline Task 2 CLI demo (`scripts/run_rag_pipeline.py`) and `demo.py` run cleanly and safely in `.venv`; Task 1 LoRA smoke test (`1/3` exact match, `FAIL`) and the `2026-12-02` recording version lag are disclosed.
