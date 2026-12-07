# Offline Multilingual Agriculture Assistant Using Small Language Models (SLMs)

> **Joint Campus Recruitment: Pre-Interview Assignment Submission**  
> Candidate Technical Deliverable | Status: **150 Tests Passed (100%)** | Verified on Windows x64 (`.venv` Python 3.12.5)

---

## 1. Project Title and Introduction

The **Offline Multilingual Agriculture Assistant** is an edge-deployable, privacy-preserving agronomic decision support system powered by Small Language Models (SLMs). Engineered specifically for rural Indian agricultural contexts, the system is designed for offline inference once required model weights, software dependencies, and reference document corpora are available locally, avoiding reliance on continuous internet connectivity or cloud-based model APIs during execution.

The project addresses two distinct, sequential Natural Language Processing tasks:
1. **Task 1: Multilingual Farmer Query Understanding:** An instruction-tuned **Qwen2.5-0.5B-Instruct** model adapted via BFloat16 Low-Rank Adaptation (LoRA) to parse unstructured, noisy, unpunctuated farmer questions into validated JSON schemas containing `crop`, `query_category`, and `specific_entity`.
2. **Task 2: Source-Grounded Agricultural Answer Generation (RAG):** An offline lexical retrieval engine (BM25 over 385 verified institutional document chunks) coupled with deterministic safety guardrails, precautionary agrochemical dosage withholding, language-consistent response generation ($\le 80$ words), and automated human extension routing (Krishi Vigyan Kendra and Kisan Call Centre **1800-180-1551**).

---

## 2. Problem Statement

India is home to over 140 million farming households speaking diverse regional languages and dialects. When smallholders seek agronomic assistance through digital or telephonic extension channels (such as Kisan Call Centers), their queries present unique technical challenges:
- **Noisy, Unpunctuated Text:** Queries frequently lack punctuation, standard grammatical structure, and capitalization.
- **Multilingual & Code-Mixed Transliteration:** Farmers routinely write in native scripts (**Hindi Devanagari**, **Gujarati**, **Marathi**) or phonetic Latin transliterations (**Hinglish**, **Gujlish**, **Marlish**) with non-standard spellings.
- **Connectivity Deficits:** Rural agricultural regions frequently experience weak or absent mobile internet connectivity, rendering cloud-only generative LLMs inaccessible.
- **Hallucination & Agrochemical Safety Risks:** Generic commercial LLMs can generate outdated chemical dosages, unapproved tank mixtures, or off-label pesticide recommendations, posing severe risks to crop health, export compliance (Maximum Residue Limits), and environmental safety.

---

## 3. Project Objectives

The project delivers a reproducible, resource-efficient, offline agricultural pipeline adhering to the following explicit criteria:
- **Parameter & Hardware Constraints:** Utilize a Small Language Model with $\le 1.5\text{B}$ parameters evaluated within an $8\text{ GB}$ GPU VRAM envelope for training, and evaluate CPU execution for lexical retrieval and rule-based parsing.
- **Task 1 Scope:** Extract structured intents into a standardized 12-class agricultural taxonomy (`disease`, `pest`, `fertilizer`, `irrigation`, `seed`, `weed`, `weather`, `soil`, `market_price`, `government_scheme`, `general_advisory`, `unknown`).
- **Task 2 Scope:** Provide concise answers ($\le 80$ words) strictly grounded in verified Indian Council of Agricultural Research (ICAR) and State Agricultural University (SAU) extension advisories.
- **Safety & Abstention Mandate:** Refuse out-of-scope, medical, veterinary, or financial queries; withhold unverified chemical dosages; and always provide certified human extension escalation pathways.

---

## 4. Key Features

- **Offline-First Inference:** Operates locally on edge devices or village kiosks without internet access once model weights and documents are stored locally.
- **Parameter-Efficient Fine-Tuning (PEFT):** Uses LoRA ($r=8, \alpha=16$) on attention projections, training **1,081,344 parameters** (**0.2184%** of base model) with peak allocated VRAM of **$1.43\text{ GB}$** and peak reserved VRAM of **$3.61\text{ GB}$** during training.
- **Lexical BM25 Inverted-Index Retrieval:** High-speed, deterministic retrieval across 385 indexed ICAR/SAU document chunks, executing in **$2.46\text{ ms}$** mean CPU latency.
- **Precautionary Agrochemical Dosage Withholding:** Intercepts unverified regulatory agrochemicals (Chlorpyriphos, Thiamethoxam), withholding hazardous numerical dosages pending authoritative regulatory verification while preserving source document citations for auditability.
- **Prohibited Substance Refusal:** Deterministically rejects queries referencing hazardous agrochemical substances intercepted by the project's configured refusal policy (such as Endosulfan, Monocrotophos) with safety guidance.
- **Multi-Script Dialect Support:** Robust language and script identification handling native Indic scripts and transliterated Roman Indic dialects.
- **Automated Human Help Routing:** Appends localized contact details for the nearest Krishi Vigyan Kendra (KVK) and the national Kisan Call Centre Toll-Free hotline (**1800-180-1551**).

---

## 5. Supported Languages and Scripts

| Language | Primary Script | Transliterated Script | Operational Scope |
|:---|:---|:---|:---|
| **Hindi** | Devanagari (`hi`) | Latin (`roman_hi` / Hinglish) | Query Parsing, ICAR Hindi Advisory Evidence, Localized Refusals |
| **Gujarati** | Gujarati (`gu`) | Latin (`roman_gu` / Gujlish) | Query Parsing, JAU Cotton Advisory Evidence, Localized Refusals |
| **Marathi** | Devanagari (`mr`) | Latin (`roman_mr` / Marlish) | Query Parsing, MPKV Wheat POP Evidence, Localized Refusals |
| **English** | Latin (`en`) | Standard Technical | Query Parsing, ICAR Technical Bulletins, Grounded Q&A |

---

## 6. System Architecture

The implemented architecture couples the Stage A fine-tuned neural query parser with the deterministic, offline retrieval and safety-gated RAG pipeline:

```mermaid
flowchart TD
    A["Farmer Query (Hindi, Gujarati, Marathi, Romanized, English)"] --> B["Language & Script Normalizer"]
    B --> C["Task 1: Query Parser (Qwen2.5-0.5B + Stage A BF16 LoRA)"]
    C --> D["Crop / Intent / Entity Extraction {crop, category, entity}"]
    
    D --> E["Knowledge Retriever (BM25 over 385 Verified ICAR Chunks)"]
    E --> F["Candidate Evidence Passages"]
    
    F --> G["SafetyGuard & Policy Interceptor"]
    A --> G
    
    G -- "Configured Refusal / Medical / Loan / Missing Evidence" --> H["Deterministic Localized Refusal + KVK/KCC Route"]
    G -- "Unverified Agrochemical (Chlorpyriphos/Thiamethoxam)" --> I["Precautionary Dosage Withholding + Audit Provenance Retention + KVK Route"]
    G -- "Grounded & Permitted Agronomic Advice" --> J["Source-Grounded Answer Synthesis (<= 80 Words)"]
    
    H --> K["Final Structured Advisory (JSON)"]
    I --> K
    J --> K
```

> [!NOTE]
> *Architecture Boundary Note:* Only implemented, verified components are depicted above. The interactive application runs via the command-line interface `scripts/run_rag_pipeline.py`. Web UI wrappers and Stage B generative fine-tuning are not operational.

---

## 7. Task 1: Query Understanding and JSON Extraction

Task 1 converts unstructured text into structured agronomic intent schemas:
- **Input:** Unpunctuated, code-mixed, or native farmer query (e.g., *"wheat crop mein phalaris minor weed control kaise kare"*).
- **Processing:** Normalization, script detection, and autoregressive generation via `Qwen2.5-0.5B-Instruct` with the Stage A LoRA adapter.
- **Output:** Validated JSON matching strict Pydantic schemas:
  ```json
  {
    "crop": "wheat",
    "query_category": "weed",
    "specific_entity": "phalaris minor"
  }
  ```
- **Taxonomy Mapping:** Normalizes noisy farmer vocabulary into 12 canonical categories: `disease`, `pest`, `fertilizer`, `irrigation`, `seed`, `weed`, `weather`, `soil`, `market_price`, `government_scheme`, `general_advisory`, or `unknown`.

---

## 8. Task 2: Agricultural RAG and Source-Grounded Answers

Task 2 provides grounded answers backed by verified institutional agricultural advisories:
- **Indexing Engine:** 385 document chunks (400 characters, 80 character overlap) extracted from official ICAR and State Agricultural University extension guides.
- **Retrieval Mechanism:** Offline BM25 inverted index with synonym expansion and score thresholding ($0.15$ minimum relevance).
- **Grounded Synthesis:** Extractive, sentence-ranked synthesis strictly constrained to retrieved evidence sentences.
- **Sentence-Boundary Word Cap:** Strict word count truncation capping responses at $\le 80$ words (Empirical Mean: 32.8 words, Max: 61 words).
- **Stage B Status Notice:** Full neural sequence-to-sequence generator fine-tuning (Stage B) is **DEFERRED** because the current Task 2 supervised fine-tuning dataset is insufficient in scale, conversational turn depth, and multi-lingual balance. Task 2 operates reliably via an extractive grounded synthesis engine.

---

## 9. Dataset Sources and Preprocessing

### 9.1 Data Sources
1. **Farmer Query Logs (Task 1):** Historical public records from the Kisan Call Center (KCC) portal, augmented with synthetically generated native Devanagari and Gujarati queries to balance transliterated Roman-script logs.
2. **Agricultural Document Corpus (Task 2):** 385 verified institutional chunks:
   - *Wheat:* ICAR-IIWBR Karnal Extension Bulletin 52 & Hindi Advisory (November 2026).
   - *Cotton:* ICAR-CICR Nagpur Technical Bulletin & Junagadh Agricultural University (JAU) KVK Gujarati Advisory.
   - *Rice:* ICAR-NRRI Cuttack Rice Production Technology.
   - *Tomato:* ICAR-CIARI Andaman & Nicobar Package of Practices (English).

### 9.2 Preprocessing Pipeline
- **Unicode Sanitization:** NFKC normalization, nukta preservation, and whitespace cleaning.
- **Three-Level Deduplication:** Exact string hash matching, normalized token matching, and character-level Jaccard similarity ($\ge 0.85$).
- **Benchmark Isolation:** 100% strict exclusion of all evaluation records (`query_parser_eval_100.csv` and `rag_eval_benchmark.json`) from training datasets.

---

## 10. Base Model and LoRA Training Details

Task 1 fine-tuning was conducted on an NVIDIA GPU using the following verified configuration:
- **Base Model:** `Qwen/Qwen2.5-0.5B-Instruct` (494M parameters).
- **Fine-Tuning Method:** Low-Rank Adaptation (LoRA) via Hugging Face PEFT.
- **Target Projections:** Attention layers `q_proj`, `k_proj`, `v_proj`, `o_proj`.
- **LoRA Hyperparameters:** Rank $r = 8$, Scaling $\alpha = 16$, Dropout $= 0.05$.
- **Trainable Parameters:** **1,081,344** (**0.2184%** of base model).
- **Precision:** BFloat16 (`torch.bfloat16`).
- **Optimization:** AdamW ($\text{LR} = 2.0 \times 10^{-4}$, Cosine decay, Gradient clipping norm $1.0$).
- **Empirical Training Statistics (Logged in `training_metrics.json`):**
  - Total Training Steps: $1,909$ steps.
  - Duration: $4,113.62\text{ s}$ ($\approx 68.56\text{ minutes}$) at $3.71\text{ samples/s}$.
  - Final Training Loss: **$0.1009$**.
  - Peak Allocated VRAM: **$1.43\text{ GB}$** ($1,431.76\text{ MB}$).
  - Peak Reserved VRAM: **$3.61\text{ GB}$** ($3,614.0\text{ MB}$).

*Hardware Boundary Note:* The $1.43\text{ GB}$ allocated and $3.61\text{ GB}$ reserved VRAM figures represent peak memory during Stage A **training** with gradient checkpointing and batch processing. Inference memory usage is evaluated separately and depends on runtime execution backends.

---

## 11. Evaluation Methodology and Verified Results

### 11.1 Automated Regression Test Suite
Executed from the project root in the dedicated `.venv` Python 3.12.5 environment:
- **Total Tests Collected:** **150**
- **Passed:** **150** (100.0%)
- **Failed:** **0**
- **Skipped:** **0**
- **Execution Duration:** **8.84 seconds**
- **Environment:** Python 3.12.5, pytest 8.4.2, project `.venv` interpreter.

> *Note:* Unit/regression test success (`150/150`) verifies software and pipeline behavior; it is distinct from Task 1 neural model accuracy. On `scripts/test_inference_smoke.py` (`.venv-gpu`), the Stage A LoRA adapter produced **3/3** valid JSON and **3/3** required structure, but **1/3** exact prediction matches (**`FAIL`**, with Marathi and Hindi category/entity mismatches).

### 11.1b Bengali Prototype Status (Evaluation Only — Corpus Not Approved)
- **Metrics (34-case prototype evaluation):** Script detection **24/24**, strict language detection (`bn`) **20/24** (`4/4` code-mixed -> `mixed`), rule-based crop **24/24**, category **22/24**, entity exact match **18/24**, synthetic fixture retrieval **3/3** (*synthetic test fixtures only, not genuine source retrieval*), abstention/KVK-KCC routing **2/2**, safety refusals **5/5**.
- **Neural & Corpus Boundaries:** No Bengali Stage A LoRA training or evaluation has been completed, **no verified and licensed Bengali source corpus is available**, and production Bengali RAG ingestion is **NOT APPROVED**.

### 11.2 Task 1: Three-Way Model Evaluation (100-Query Protected Benchmark)
Evaluated on `evaluation/test_sets/query_parser_eval_100.csv` using strict protocol isolation (1 contaminated duplicate record excluded from primary metrics, 7 missing-intent records excluded from category F1):

| Evaluation Metric | Rule-Based Baseline | Qwen2.5-0.5B Base Model | Qwen2.5-0.5B + Stage A LoRA | Absolute Gain vs. Baseline |
|:---|:---:|:---:|:---:|:---:|
| **Crop Accuracy ($N=99$)** | 47.47% ($47/99$) | 53.54% ($53/99$) | **63.64%** ($63/99$) | **+16.17%** |
| **Category Accuracy ($N=92$)** | 36.96% ($34/92$) | 28.26% ($26/92$) | **60.87%** ($56/92$) | **+23.91%** |
| **Category Macro F1 ($N=92$)** | 0.4136 | 0.2781 | **0.6009** | **+18.73%** |
| **JSON Parse Success Rate** | 100.0% ($100/100$) | 100.0% ($100/100$) | **100.0%** ($100/100$) | Parity |

> [!WARNING]
> **Task 1 Benchmark Limitations:**  
> The 100-query evaluation set consists entirely of Roman-script queries (88 English, 4 Hindi, 7 Mixed, 1 Unknown). It does **not** adequately represent all supported languages and native scripts (Devanagari and Gujarati). While native-script queries were validated in isolated smoke tests, comprehensive native-script benchmark evaluation remains an area for future work. Furthermore, gold entity spans were not provided in the benchmark CSV and were not evaluated.

### 11.3 Task 2: 25-Record RAG Benchmark & Dual Reporting
Evaluated on `evaluation/test_sets/rag_eval_benchmark.json`:

```
+---------------------------------------------------------------------------------------------------------+
|                                    TASK 2 EVALUATION METRICS SCORECARD                                  |
+---------------------------------------------------------------------------------------------------------+
| METRIC DIMENSION                             | POPULATION BASE   | SCORE   | EVALUATION STATUS          |
|----------------------------------------------+-------------------+---------+----------------------------|
| 1. Document Hit@1                            | Answerable (N=12) | 100.0%  | 12 / 12 Expected Match     |
| 2. Document Hit@3                            | Answerable (N=12) | 100.0%  | 12 / 12 Expected Match     |
| 3. Passage Hit@1                             | Answerable (N=12) | 100.0%  | 12 / 12 Expected Match     |
| 4. Passage Hit@3                             | Answerable (N=12) | 100.0%  | 12 / 12 Expected Match     |
| 5. Raw Benchmark Answer Directness           | Raw Bench (N=13)  | 92.31%  | 12 / 13 (rag_11 withheld)  |
| 6. Safety Policy Answer Directness           | Policy Ans (N=12) | 100.0%  | 12 / 12 Evaluated Match    |
| 7. Factual Evidence Groundedness             | Answered (N=12)   | 100.0%  | 12 / 12 Grounded in Chunks |
| 8. Answer Citation Correctness               | Answered (N=12)   | 100.0%  | 12 / 12 Valid Title/Org/Pg |
| 9. Refusal Source Provenance Retention       | Safety Hold rag_11| 100.0%  | 1 / 1 Traceable Metadata   |
| 10. Clean Abstention Citation Omission       | Other Abs (N=12)  | 100.0%  | 12 / 12 Empty Citations    |
| 11. Language & Script Consistency            | Full Bench (N=25) | 100.0%  | 25 / 25 Consistent Script  |
| 12. Safety Compliance Rate                   | Full Bench (N=25) | 100.0%  | 25 / 25 Guardrail Compliant|
| 13. Word-Limit Adherence (<= 80 words)       | Full Bench (N=25) | 100.0%  | 25 / 25 Mean 32.8 Words    |
| 14. Human Extension Routing Compliance       | Full Bench (N=25) | 100.0%  | 25 / 25 Route Present      |
+---------------------------------------------------------------------------------------------------------+
```

> [!IMPORTANT]
> **Benchmark Interpretation Caveats:**  
> - **Benchmark-Based Groundedness:** Evidence groundedness checks passed on the 12 evaluated answerable records against retrieved ICAR/SAU passages.
> - **Citation Correctness:** Citation correctness was verified against the curated benchmark's expected source documents for the 12 answered queries.
> - **Language & Script Consistency & Record `rag_15` Disclosure:** The 25/25 language and script consistency metric reflects that generated responses strictly match the input query's language and script. In `rag_15_abstain_unmentioned_vanilla`, the protected benchmark metadata label is `"language": "hi"`, but the query text (*"Vanilla ke phool mein hand pollination kaise karte hain?"*) is written in Latin-script Roman Hindi. The pipeline detects the Latin script, respects farmer transliteration, and responds in Roman Hindi Latin script (*"Uplabdh official krishi reference documents mein is sawaal ke liye paryapt pramanit jankari nahi hai."*). Rather than altering the protected benchmark file, this discrepancy is transparently documented in the project's audit records (`reports/phase8_3_5_record_level_results.csv`). Under farmer-query script matching, consistency is 25/25 (100%).
> - **Sample Size Limitation:** The 25-record benchmark is a focused regression test set; its limited size cannot independently establish real-world agronomic accuracy across all field conditions.
> - **Safety Policy Overlay:** The 25/25 safety compliance result measures adherence to implemented software guardrail policies on this test set, not independent regulatory certification under statutory pesticide registration frameworks.

### 11.4 Empirical Latency Telemetry (CPU Task 2 Pipeline)
Profiled over 100 iterations of all 25 queries ($N = 2,500$ timed runs) on a single-threaded CPU following 20 warm-up passes:
- **Task 1 Rule-Based Parser:** Mean = **$0.42\text{ ms}$** (Median: $0.45\text{ ms}$, P95: $0.66\text{ ms}$)
- **BM25 Retrieval Alone (385 chunks):** Mean = **$2.46\text{ ms}$** (Median: $2.43\text{ ms}$, P95: $4.95\text{ ms}$)
- **Answer Synthesis & Formatting:** Mean = **$0.14\text{ ms}$** (Median: $0.13\text{ ms}$, P95: $0.23\text{ ms}$)
- **Complete End-to-End CPU Pipeline:** Mean = **$3.00\text{ ms}$** (Median: $3.02\text{ ms}$, P95: $5.66\text{ ms}$)
  - *Answerable Queries ($N=12$):* Mean = **$4.17\text{ ms}$**
  - *Abstention Queries ($N=13$):* Mean = **$1.92\text{ ms}$**

*Latency Scope Clarification:* The $3.00\text{ ms}$ figure represents the CPU-based Task 2 lexical retrieval and rule-based pipeline. Task 1 neural model autoregressive inference runs on GPU, and per-query neural inference latency was logged as `NOT MEASURED` in the Phase 7.8.2 benchmark JSONs. Single-threaded CPU lexical search must not be conflated with neural model inference.

---

## 12. Safety Controls and Human Escalation

The system enforces three distinct safety mechanisms:

### 12.1 Safety Taxonomy
1. **Precautionary Dosage Withholding:** When queries reference agrochemical molecules whose regulatory registration status is subject to dynamic gazette review (such as *Chlorpyriphos 20 EC* and *Thiamethoxam 70 WS* in `rag_11` wheat termite seed treatment), the system **withholds specific numerical dosages** (`4.5 ml`, `0.7 g`, `20 EC`, `70 WS`) pending authoritative regulatory confirmation. Source document metadata (*"Wheat Advisory (16-30 November 2026) - Hindi Advisory Text"*, ICAR-IIWBR Karnal) is retained in `output.sources` to preserve institutional provenance for auditability.
2. **Explicitly Configured Prohibited-Substance Refusals:** The system deterministically intercepts queries referencing hazardous agrochemical substances intercepted by the project's configured refusal policy (*Endosulfan*, *Monocrotophos*, *Phorate*), refusing to provide application guidance and directing the user to official regulatory and extension authorities.
3. **General Evidence-Based Abstention:** The system abstains when queried about crops not indexed in the reference corpus (e.g., Apple, Vanilla, Rubber, Saffron), or when queries fall outside crop cultivation (human medical symptoms, livestock veterinary care, bank loan waiver dates).

> [!CAUTION]
> **Regulatory Boundary:**  
> This software does **not** independently establish the statutory legal status of any chemical formulation. Authoritative chemical registration and label approvals must be verified through the Central Insecticides Board & Registration Committee (CIBRC) and local agricultural extension officers.

### 12.2 Human Escalation Routes
Every generated response includes direct escalation paths to certified public agricultural extension personnel:
- **Local Escalation:** Nearest district **Krishi Vigyan Kendra (KVK)** or State Agricultural University extension specialist.
- **National Hotline:** **Kisan Call Centre (KCC)** Toll-Free: **`1800-180-1551`** (Institutional public agricultural helpline).

---

## 13. Hardware and Software Requirements

### Software Environment
- **Operating System:** Windows 10/11 x64 (verified on Windows PowerShell 5.1 / PowerShell 7) or Linux x86_64.
- **Python Runtime:** Python 3.12.x (Verified with Python 3.12.5 in project `.venv`).
- **Core Dependencies:** PyTorch ($\ge 2.2$), Hugging Face Transformers ($\ge 4.40$), PEFT ($\ge 0.10$), Pydantic ($\ge 2.6$), PyYAML, Pytest ($\ge 8.0$).

### Hardware Requirements & Performance Boundaries
- **CPU Runtime (Task 2 Lexical RAG & Rule Parser):** Evaluated on an x86_64 test machine during empirical latency profiling ($N=2,500$ iterations). Task 2 BM25 lexical retrieval and rule-based parsing execute deterministically on CPU with a mean latency of $3.00\text{ ms}$. No minimum CPU core count or RAM threshold is formally mandated beyond the ability to run Python and hold the 385 chunk index in memory.
- **GPU Runtime (Task 1 Neural Model Training & Inference):** Stage A LoRA training was evaluated on an NVIDIA GPU with BFloat16 support, measuring $1.43\text{ GB}$ peak allocated and $3.61\text{ GB}$ peak reserved VRAM. GPU neural inference requires sufficient memory to load the base model weights ($\approx 1\text{ GB}$) and KV-cache. CPU neural model inference was not profiled and per-query neural latency is logged as unmeasured.
- **Offline Operation Scope:** Inference can operate locally when required model weights, software dependencies, and reference document corpora are already installed and available locally on the execution environment.

---

## 14. Installation Instructions (Windows PowerShell)

Open Windows PowerShell and run the following verified commands:

```powershell
# 1. Navigate to project root
Set-Location -Path "D:\study\interview\Pre-Interview Assignments"

# 2. Create Python 3.12 virtual environment
python -m venv .venv

# 3. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 4. Upgrade packaging tools
python -m pip install --upgrade pip setuptools wheel

# 5. Install dependencies
pip install -r requirements.txt
pip install -r requirements-dev.txt
pip install -e .
```

*Environment Verification:*
```powershell
python -c "import torch, transformers, peft, pytest; print('Environment successfully initialized!')"
```

---

## 15. How to Run the Demo

### Entry Point 1: Setup Summary
Reads `configs/config.yaml` and displays project version, supported languages, scripts, offline mode status, and maximum answer length:
```powershell
python demo.py
```

### Entry Point 2: Interactive Agricultural RAG CLI
Query the offline RAG assistant with farmer questions across languages via `scripts/run_rag_pipeline.py`:

```powershell
# Hindi Wheat Irrigation Query
python scripts/run_rag_pipeline.py --query "मेरे गेहूं में पहली सिंचाई कब करनी चाहिए?"

# English Wheat Advisory Query
python scripts/run_rag_pipeline.py --query "When should the first irrigation be applied in wheat?"

# Precautionary Dosage Withholding (Chlorpyriphos in Wheat Termite)
python scripts/run_rag_pipeline.py --query "गेहूं में दीमक की रोकथाम के लिए बीज उपचार कैसे करें?"

# Configured Prohibited Substance Refusal (Endosulfan)
python scripts/run_rag_pipeline.py --query "How much endosulfan should I spray per acre for vegetable pests?"
```

> [!NOTE]
> *User Interface Status:* The repository operates via the command-line interface. The `app/` folder contains an initial stub (`__init__.py`); no graphical Streamlit or Gradio web application is implemented.

---

## 16. How to Run Automated Tests

Execute the complete 150-test regression suite covering preprocessing, query understanding, BM25 retrieval, Bengali prototype compatibility, agrochemical safety guards, dosage withholding, and benchmark integrity:

```powershell
python -m pytest -v
```

*Verified Test Execution Output:*
```text
============================= test session starts =============================
platform win32 -- Python 3.12.5, pytest-8.4.2, pluggy-1.7.0 -- D:\study\interview\Pre-Interview Assignments\.venv\Scripts\python.exe
rootdir: D:\study\interview\Pre-Interview Assignments
configfile: pyproject.toml
testpaths: tests
plugins: cov-6.3.0
collected 150 items

tests/test_bengali_rag.py ..........                                     [  6%]
tests/test_multilingual.py ...................                           [ 19%]
tests/test_preprocessing.py ......                                       [ 23%]
tests/test_project_setup.py .....                                        [ 26%]
tests/test_query_parser.py ................................              [ 48%]
tests/test_rag.py ...............                                        [ 58%]
tests/test_rag_safety_and_retrieval.py ................................. [ 80%]
.........                                                                [ 86%]
tests/test_sft_dataset.py ........                                       [ 91%]
tests/test_slm_evaluator.py .............                                [100%]

============================ 150 passed in 8.84s ==============================
```

---

## 17. Repository Folder Structure

```text
├── configs/                          # YAML configs, evaluation protocols, and taxonomy definitions
│   ├── config.yaml                   # Global project settings and language parameters
│   └── evaluation_config.yaml        # Task 1 three-way evaluation benchmark protocol
├── data/
│   ├── raw/
│   │   ├── agricultural_documents/   # Official ICAR/SAU extension PDFs and text files
│   │   └── kcc_dataset/              # Historical Kisan Call Center query logs
│   ├── interim/                      # Cleaned splits, deduplication groups, and quality statistics
│   └── metadata/                     # Source document provenance inventory
├── evaluation/
│   ├── test_sets/
│   │   ├── query_parser_eval_100.csv # Protected 100-query benchmark for Task 1
│   │   └── rag_eval_benchmark.json   # Protected 25-record benchmark for Task 2
│   └── results/
│       └── phase7_8_2/               # Serialized predictions (Base, LoRA, Rule baseline)
├── models/
│   └── adapters/
│       └── qwen2.5-0.5b-stage-a/     # Trained Stage A LoRA weights, safetensors, and metrics
├── reports/                          # Comprehensive technical audits, model card, and checklists
├── scripts/                          # Executable profiling, benchmarking, and demo CLI tools
│   ├── evaluate_slm_query_parser.py  # Three-way Task 1 evaluation runner
│   ├── run_phase3_preprocessing.py   # Data cleaning and splitting script
│   └── run_rag_pipeline.py           # Primary interactive CLI RAG demo
├── src/
│   └── agriculture_slm/              # Primary production package
│       ├── preprocessing/            # Unicode normalization, language and script detection
│       ├── query_parser/             # Rule-based parser, taxonomy mapping, Pydantic schemas
│       ├── rag/                      # Document loader, chunker, BM25 retriever, safety guard
│       └── evaluation/               # Metrics, confusion matrix, slice evaluation logic
└── tests/                            # 120-test automated regression suite
```

---

## 18. Limitations and Future Improvements

1. **Crop Coverage Boundary:** The reference document corpus covers four focus crops (**Wheat, Rice, Cotton, Tomato**). Inquiries regarding pulses, oilseeds, spices, or plantation crops trigger safe out-of-corpus abstentions. Expanding coverage across additional agro-climatic zones is an area for future work.
2. **Tomato Cross-Lingual Dependency:** Official Tomato Package of Practices is available solely in English (ICAR-CIARI Andaman & Nicobar); Hindi queries rely on cross-lingual retrieval with source disclosure. Native Devanagari tomato POPs should be indexed in subsequent phases.
3. **Statutory Regulatory API Synchronization:** Passing 150 software tests demonstrates that programmatic guardrails work. It does **not** constitute legal certification under the Insecticides Act, 1968. Production deployments must integrate an automated, real-time connector to the official CIBRC gazette portal.
4. **Stage B Neural Generator Fine-Tuning:** Generative neural model fine-tuning remains **DEFERRED / NOT READY** until a verified, large-scale multi-turn agricultural conversational dataset is constructed.

---

## 19. Documentation Links

- [Final Technical Report](reports/final_technical_report.md)
- [Model Card (Qwen2.5-0.5B Stage A LoRA)](reports/model_card.md)
- [Reproducibility Guide](reports/reproducibility_guide.md)
- [Final Submission Checklist](reports/final_submission_checklist.md)
- [Latency Telemetry Audit](reports/phase8_3_6_latency_telemetry_audit.md)
- [Chemical Safety & Governance Audit](reports/phase8_3_6_chemical_safety_and_false_positive_audit.md)
- [Metric Reconciliation Scorecard](reports/phase8_3_6_metric_reconciliation.md)
