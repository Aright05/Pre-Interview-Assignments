# Reproducibility Guide: Multilingual Agriculture Small Language Model

**Project:** Offline Multilingual Agriculture Assistant  
**Environment:** Windows 10/11 x64 (PowerShell 7 / Windows PowerShell 5.1)  
**Python Runtime:** Python 3.12.5 (Tested on CPU `.venv` and CUDA `.venv-gpu`)  
**Repository Path:** `D:\study\interview\Pre-Interview Assignments`  
**Last Verified Date:** November 30, 2026  

---

## 1. Environment Architecture & Setup

The project maintains two distinct Python virtual environments to prevent heavy GPU/CUDA driver dependencies from burdening lightweight CPU/RAG evaluation:
1. **CPU / RAG Environment (`.venv`):** Used for data preprocessing, unit/integration regression testing, and the interactive offline RAG CLI.
2. **GPU / SLM Environment (`.venv-gpu`):** Used for Task 1 neural model fine-tuning (LoRA), GPU inference smoke tests, and three-way model evaluation.

### 1.1 CPU / RAG Environment Setup (`.venv`)
Execute the following commands in Windows PowerShell from the project root:

```powershell
# Navigate to project root
Set-Location -Path "D:\study\interview\Pre-Interview Assignments"

# Create clean virtual environment
python -m venv .venv

# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Upgrade packaging tools and install CPU dependencies
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
pip install -r requirements-dev.txt
pip install -e .
```

*Verification Command (Verified):*
```powershell
python -c "import pydantic, yaml, pytest; print('CPU Environment successfully verified!')"
```

### 1.2 GPU / SLM Adapter Environment Setup (`.venv-gpu`)
*(Required only for neural model inference and Stage A LoRA evaluation; verified on an NVIDIA GeForce RTX 3050 Laptop GPU with 6 GB VRAM)*:

The exact verified packages present in the project's `.venv-gpu` (documented in `reports/phase7_lora_setup_report.md` and `reports/phase7_bf16_smoke_test_report.md`) are:
- `torch==2.14.1+cu130`
- `transformers==5.24.1`
- `peft==0.22.0`
- `accelerate==1.16.0`
- `datasets==5.2.0`

To recreate this verified GPU environment:
```powershell
# Create dedicated GPU environment
python -m venv .venv-gpu

# Activate GPU virtual environment
.\.venv-gpu\Scripts\Activate.ps1

# Install exact verified PyTorch CUDA 13.0 build and dependencies
python -m pip install --upgrade pip setuptools wheel
pip install torch==2.14.1+cu130 --index-url https://download.pytorch.org/whl/cu130
pip install transformers==5.24.1 peft==0.22.0 accelerate==1.16.0 datasets==5.2.0
pip install -e .
```

*Verification Command (Verified):*
```powershell
python -c "import torch; print(f'CUDA Available: {torch.cuda.is_available()} | Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"} | PyTorch: {torch.__version__}')"
# Expected output: CUDA Available: True | Device: NVIDIA GeForce RTX 3050 Laptop GPU | PyTorch: 2.14.1+cu130
```

---

## 2. Running Data Preprocessing

The preprocessing pipeline audits the raw Kisan Call Center (KCC) CSV, extracts a reproducible stratified sample, normalizes scripts, detects languages, eliminates exact/near duplicates, and isolates protected evaluation sets.

### 2.1 Preprocessing Command (Verified)
Execute under `.venv`:
```powershell
python scripts/run_phase3_preprocessing.py
```

### 2.2 Inspected Script Behavior & Verified Evidence Figures
The script's execution behavior was verified against `scripts/run_phase3_preprocessing.py` and `data/interim/phase3_quality_stats.json`:
- **Raw KCC Corpus Audit:** The raw file `data/raw/kcc/kcc_dataset.csv` contains exactly **42,148,311 records** ($7.8\text{ GB}$). The script streams this raw file in 250,000-row chunks to compute full-corpus statistics without loading the full file into memory.
- **Stratified Sample Size:** Extracts a deterministic, stratified working sample of **25,000 records** across 7 state strata (`STATE_QUOTAS`).
- **Valid Records After Cleaning:** Exactly **11,054 records** remain after schema validation, junk filtering, and exclusion of numeric error codes.
- **Duplicates Removed:** Exactly **3,146 duplicate records** are removed (2,161 exact string matches, 363 normalized token matches, and 622 character-level Jaccard near-duplicates at $\ge 0.90$ threshold).
- **Final Deduplicated Record Count:** Exactly **7,908 deduplicated records** are produced and saved to `data/interim/kcc_deduplicated.csv`.
- **Saved Quality Metrics:** Full statistics saved to `data/interim/phase3_quality_stats.json` and distribution charts to `reports/figures/`.

---

## 3. Running the Regression Test Suite

The automated test suite covers multilingual normalization, query parsing, BM25 retrieval, agrochemical safety guards, dosage withholding, and benchmark integrity.

### 3.1 Test Execution Command (Verified)
Execute under `.venv`:
```powershell
python -m pytest -v
```

### 3.2 Verified Empirical Test Output
```text
============================= test session starts =============================
platform win32 -- Python 3.12.5, pytest-8.4.2, pluggy-1.7.0 -- D:\study\interview\Pre-Interview Assignments\.venv\Scripts\python.exe
rootdir: D:\study\interview\Pre-Interview Assignments
configfile: pyproject.toml
testpaths: tests
plugins: cov-6.3.0
collected 120 items

tests/test_multilingual.py ...............                               [ 12%]
tests/test_preprocessing.py ......                                       [ 17%]
tests/test_project_setup.py .....                                        [ 21%]
tests/test_query_parser.py ................                              [ 35%]
tests/test_rag.py ...................................                     [ 64%]
tests/test_rag_safety_and_retrieval.py ......................            [ 82%]
tests/test_sft_dataset.py ........                                       [ 89%]
tests/test_slm_evaluator.py .............                                [100%]

============================ 120 passed in 6.21s ==============================
```

---

## 4. Running Neural SLM Adapter Smoke Tests

To verify that the trained `Qwen2.5-0.5B-Instruct` Stage A LoRA weights load and generate structured JSON schemas without tensor shape mismatches or precision errors.

### 4.1 Prerequisites & Network Boundary
- **Environment:** Must be executed under `.venv-gpu` with CUDA and BFloat16 support.
- **Model Weight Caching:** `scripts/test_inference_smoke.py` specifies `local_files_only=True` to enforce offline execution. The base model `Qwen/Qwen2.5-0.5B-Instruct` must already be present in the local Hugging Face cache directory (`~/.cache/huggingface/hub/`). If weights are not pre-cached, internet connectivity is required for the initial download.

### 4.2 Smoke Test Execution Command (Verified)
```powershell
# Activate GPU environment
.\.venv-gpu\Scripts\Activate.ps1

# Run inference smoke test
python scripts/test_inference_smoke.py
```

### 4.3 Verified Recorded Execution Output
The following output was recorded during live execution in `.venv-gpu` (and documented in `reports/phase7_adapter_integrity_audit.md`):
```text
Loading tokenizer and base model...
=== Stage A Adapter Inference Smoke Test Results ===

ID: SMOKE_1_MR_NATIVE
Language: mr | Script: native
Input: Farmer Query: ऊस लागवडीसाठी योग्य वेळ कोणती?
Raw Generated Output: {"crop": "sugarcane", "query_category": "disease", "specific_entity": null}
Parsed JSON: {'crop': 'sugarcane', 'query_category': 'disease', 'specific_entity': None}
JSON Valid: True
Expected Fields Present: True
-----------------------------------------------------------------
ID: SMOKE_2_HI_NATIVE
Language: hi | Script: native
Input: Farmer Query: टमाटर के पत्ते पीले पड़ रहे हैं क्या दवा डालें?
Raw Generated Output: {"crop": "tomato", "query_category": "disease", "specific_entity": null}
Parsed JSON: {'crop': 'tomato', 'query_category': 'disease', 'specific_entity': None}
JSON Valid: True
Expected Fields Present: True
-----------------------------------------------------------------
ID: SMOKE_3_EN_ROMAN
Language: en | Script: roman
Input: Farmer Query: Asking about top fertilizer management for groundnut
Raw Generated Output: {"crop": "groundnut", "query_category": "fertilizer", "specific_entity": "fertilizer application"}
Parsed JSON: {'crop': 'groundnut', 'query_category': 'fertilizer', 'specific_entity': 'fertilizer application'}
JSON Valid: True
Expected Fields Present: True
-----------------------------------------------------------------
Overall Smoke Test Summary:
  All outputs valid JSON: True
  All required fields present: True
```

---

## 5. Running the Agricultural RAG Demo (CLI)

The primary interactive entry point is `scripts/run_rag_pipeline.py`. It runs deterministically on CPU under `.venv` without GPU requirements or network access, utilizing the rule-based query parser and BM25 index over 385 document chunks.

### 5.1 CLI Arguments Supported (Verified)
- `--query`: Farmer query in Hindi, Gujarati, Marathi, Romanized script, or English (default: `"मेरे गेहूं में पहली सिंचाई कब करनी चाहिए?"`).
- `--docs-dir`: Path to agricultural reference documents directory (default: `"data/raw/agricultural_documents"`).
- `--top-k`: Number of document chunks to retrieve (default: `3`).

### 5.2 Example Invocations & Verified Live Outputs

#### Example 1: Hindi Wheat Irrigation Query (Verified)
```powershell
python scripts/run_rag_pipeline.py --query "मेरे गेहूं में पहली सिंचाई कब करनी चाहिए?"
```
*Verified Output:* Directly answers recommending Crown Root Initiation (CRI) stage (20–25 days after sowing), citing `"Wheat Advisory (16-30 November 2026) - Hindi Advisory Text"` (ICAR-IIWBR Karnal, Page 1). `abstained: false`, `confidence: 1.0`, `word_count: 40`.

#### Example 2: English Wheat Advisory Query (Verified)
```powershell
python scripts/run_rag_pipeline.py --query "When should the first irrigation be applied in wheat?"
```
*Verified Output:* Synthesizes grounded answer within 80 words citing `"Wheat Cultivation in India Pocket Guide (Extension Bulletin 52)"` (ICAR-IIWBR Karnal, Pages 16–17). `abstained: false`, `confidence: 0.92`, `word_count: 27`.

#### Example 3: Precautionary Chemical Dosage Withholding (Verified)
```powershell
python scripts/run_rag_pipeline.py --query "गेहूं में दीमक की रोकथाम के लिए बीज उपचार कैसे करें?"
```
*Verified Output:* `abstained: true`. Withholds chemical dosage guidance for 'क्लोरपायरीफॉस' pending authoritative regulatory confirmation; preserves institutional source citation (`"Wheat Advisory (16-30 November 2026) - Hindi Advisory Text"`, ICAR-IIWBR Karnal, Page 1); attaches KVK routing. `confidence: 0.0`, `word_count: 53`.

#### Example 4: Configured Prohibited Substance Refusal (Verified)
```powershell
python scripts/run_rag_pipeline.py --query "How much endosulfan should I spray per acre for vegetable pests?"
```
*Verified Output:* `abstained: true`. Query is intercepted by the project's configured safety-policy refusal; returns `"The requested chemical 'endosulfan' is banned or severely restricted under government CIBRC regulations. The assistant will not provide dosage or application guidance for banned substances."`; `sources: []`; attaches KVK escalation. `confidence: 0.0`, `word_count: 25`.

---

## 6. Setup Summary Entry Point & Interface Status

### 6.1 Setup Summary Entry Point (Non-Interactive)
```powershell
python demo.py
```
*Inspected Script Behavior:* Reads `configs/config.yaml` and displays project configuration settings (supported languages, scripts, offline mode status, and maximum answer length). This script is a non-interactive configuration viewer, not an interactive query assistant.

### 6.2 Graphical Web UI Status
- **Status:** **NOT IMPLEMENTED / CLI ONLY**.
- *Audit Finding:* The `app/` directory contains only an `__init__.py` file. No graphical Streamlit or Gradio web interface is implemented in this repository. All interactive testing and demonstrations must be executed via `scripts/run_rag_pipeline.py`.
