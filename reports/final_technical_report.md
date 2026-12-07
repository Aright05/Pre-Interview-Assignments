# Final Technical Report: Multilingual Agriculture Small Language Model (SLM) for Indian Languages

**Project:** Offline Multilingual Agriculture Assistant | **Role:** AI Engineer Trainee Pre-Interview Submission  
**Date:** November 30, 2026 | **Repository:** `agriculture-slm`  
**Test Suite:** **150 passed, 0 failed, 8.84s** (`.venv` Python 3.12.5, pytest 8.4.2)  
**Status:** Task 1: Pass with Limitations | Task 2: Pass with Limitations | Stage B: Deferred / Not Ready  

---

## 1. Problem Statement and Objectives

Over 140 million Indian farming households require timely agronomic advisory. In public channels like Kisan Call Centers (KCC), queries arrive in regional languages—**Hindi**, **Gujarati**, **Marathi**, and **transliterated Roman Indic scripts (Hinglish, Gujlish, Marlish)**—with non-standard phonetic spellings, missing punctuation, and colloquial vocabulary.

Commercial cloud LLMs pose three operational risks in rural agriculture: connectivity barriers from low-bandwidth rural networks, agronomic liability from hallucinated chemical dosages or toxic tank mixtures, and unsustainable recurring cloud API fees.

### Core Objectives:
- **Task 1 (Multilingual Query Understanding):** Parse unstructured farmer queries into structured JSON (`crop`, `query_category`, `specific_entity`) using an edge-deployable Small Language Model (<= 1.5B parameters) fine-tuned via LoRA.
- **Task 2 (Source-Grounded Agricultural RAG):** Retrieve verified ICAR and State Agricultural University (SAU) extension bulletins, synthesize concise answers (<= 80 words) matching query language and script, enforce strict safety abstentions, and route farmers to certified human extension officers (Krishi Vigyan Kendra and Kisan Call Centre Toll-Free **1800-180-1551**).

---

## 2. System Architecture & Component Integration Boundaries

The repository architecture implements two distinct subsystems:

```mermaid
flowchart TD
    subgraph Task1["Task 1: Query Understanding (Evaluated Separately)"]
        A1["Farmer Query (Multilingual / Transliterated)"] --> B1["Unicode Normalizer & Script Detector"]
        B1 --> C1["Qwen2.5-0.5B-Instruct + Stage A BF16 LoRA"]
        C1 --> D1["JSON Intent Schema {crop, category, entity}"]
    end

    subgraph Task2["Task 2: Offline Agricultural RAG Pipeline (CLI Execution Path)"]
        A2["Farmer Query"] --> B2["Rule-Based Parser (Language & Entity Mapping)"]
        B2 --> E2["BM25 Knowledge Retriever (385 ICAR/SAU Chunks)"]
        E2 --> F2["Candidate Evidence Passages"]
        F2 --> G2["SafetyGuard & Policy Interceptor"]
        A2 --> G2
        
        G2 -- "Configured Refusal / Medical / Financial / Missing Evidence" --> H2["Deterministic Refusal + KVK/KCC Route"]
        G2 -- "Precautionary Withholding (Chlorpyriphos/Thiamethoxam)" --> I2["Dosage Withheld + Provenance Retained + KVK Route"]
        G2 -- "Permitted & Grounded Agronomic Advice" --> J2["Extractive Answer Synthesis (<= 80 Words)"]
        
        H2 --> K2["Final Structured Advisory (JSON)"]
        I2 --> K2
        J2 --> K2
    end
```

### Architectural & Operational Reality:
- **Execution Boundary:** The Stage A LoRA parser was trained and evaluated standalone for Task 1. To preserve deterministic sub-5 ms CPU speed, the interactive CLI (`scripts/run_rag_pipeline.py`) invokes `RuleBasedQueryParser`; full neural coupling into Task 2 RAG remains an architectural target, not a runtime dependency.
- **Interface & Stubs:** The application runs via CLI (`scripts/run_rag_pipeline.py`). Entry point `demo.py` is a non-interactive configuration viewer (`configs/config.yaml`) without model weights. Directory `app/` is an initial stub (`__init__.py`); no web UI is implemented.
- **Offline Readiness:** Task 2 CPU RAG runs fully offline without network calls. Task 1 neural inference is architected for local offline execution once model weights and dependencies are cached locally.

![Figure 1: Overall Offline Multilingual Agriculture Assistant Architecture](figures/fig01_system_architecture.png)
*Figure 1: Overall system architecture separating Task 1 (Qwen2.5-0.5B Stage A LoRA query understanding) from Task 2 (CPU BM25 retrieval and rule-based extractive synthesis). Source: `src/agriculture_slm/rag/pipeline.py`, `scripts/run_rag_pipeline.py`, and `scripts/test_inference_smoke.py`.*

---

## 3. Dataset Sources, Preprocessing, and Limitations

### 3.1 Raw Data Sources
1. **Farmer Query Logs (Task 1):** Historical KCC portal logs across northern and western India, augmented with synthetic native Devanagari (Hindi, Marathi) and Gujarati records to counterbalance Romanized script dominance.
2. **Agricultural Document Corpus (Task 2):** 385 text chunks (400 chars, 80-char overlap) from verified public extension bulletins:
   - *Wheat:* ICAR-IIWBR Karnal Bulletin 52 & Hindi Advisory (November 2026).
   - *Rice:* ICAR-NRRI Cuttack Rice Production Guidelines.
   - *Cotton:* ICAR-CICR Technical Bulletin & JAU KVK Gujarati Cotton Advisory.
   - *Tomato:* ICAR-CIARI Andaman & Nicobar Package of Practices (English).

### 3.2 Preprocessing & Leakage Prevention
- **Corpus Audit & Sampling:** From 42,148,311 raw KCC records (7.8 GB), `scripts/run_phase3_preprocessing.py` streams 250,000-row chunks for corpus stats and samples **25,000 records** deterministically (`STATE_QUOTAS`), yielding 11,054 valid and **7,908 deduplicated records** (`data/interim/kcc_deduplicated.csv`).
- **Unicode & Script Classification:** NFKC normalization, nukta preservation, and dual-layer classification (Unicode blocks + character n-grams) handling native (`hi, gu, mr`) and Latin (`roman_hi, roman_gu, roman_mr`).
- **Benchmark Isolation:** Deduplication uses exact hashing and character Jaccard similarity (>= 0.85). Evaluation records (`query_parser_eval_100.csv`, `rag_eval_benchmark.json`) were strictly excluded (100% isolation).

![Figure 3: Phase 3 KCC Data Preprocessing Funnel and Deduplication Breakdown](figures/fig03_preprocessing_statistics.png)
*Figure 3: Preprocessing retention from 25,000 sampled KCC records to 11,054 valid records and 7,908 deduplicated records (3,146 duplicates removed across exact, normalized, and Jaccard >= 0.85 checks). Source: `data/interim/phase3_quality_stats.json`.*

![Figure 2: Stage A SFT v2 Dataset Statistics and Distributions](figures/fig02_dataset_statistics.png)
*Figure 2: Stage A SFT v2 dataset breakdown (19,111 total records across train/validation/test splits, tasks, languages, and scripts), highlighting severe native-script scarcity (31 native records, 0.16%). Source: `data/processed/sft_v2/dataset_metadata.json`.*

### 3.3 Dataset Limitations
- **Corpus Breadth:** Covers four crops (*Wheat, Rice, Cotton, Tomato*); other crops trigger abstentions.
- **Cross-Lingual Tomato Dependency:** Tomato documentation is English-only; Hindi tomato queries rely on cross-lingual retrieval with institutional attribution.

---

## 4. Supported Languages and Scripts

| Language | Primary Script | Transliterated Script | Operational Scope |
|:---|:---|:---|:---|
| **Hindi** | Devanagari (`hi`) | Latin (`roman_hi` / Hinglish) | Query Parsing, ICAR Hindi Advisory Evidence, Localized Refusals |
| **Gujarati** | Gujarati (`gu`) | Latin (`roman_gu` / Gujlish) | Query Parsing, JAU Cotton Advisory Evidence, Localized Refusals |
| **Marathi** | Devanagari (`mr`) | Latin (`roman_mr` / Marlish) | Query Parsing, MPKV Wheat POP Evidence, Localized Refusals |
| **English** | Latin (`en`) | Standard Technical | Query Parsing, ICAR Technical Bulletins, Grounded Q&A |

---

## 5. Task 1: Model, LoRA Configuration, and Evaluation Results

### 5.1 Architecture & Training Hyperparameters
- **Base Foundation Model:** `Qwen/Qwen2.5-0.5B-Instruct` (494M parameters).
- **Fine-Tuning Method:** LoRA on attention projections (`q_proj, k_proj, v_proj, o_proj`) ($r = 8, \alpha = 16, \text{dropout} = 0.05$).
- **Trainable Parameters:** **1,081,344** (**0.2184%** of 494M base parameters).
- **Precision & Environment:** BFloat16 (`torch.bfloat16`) on NVIDIA GeForce RTX 3050 Laptop GPU (6 GB VRAM, `sm_86`) under `.venv-gpu` (`torch==2.14.1+cu130`).
- **Optimization:** AdamW ($	ext{LR} = 2.0 \times 10^{-4}$, Cosine decay, Gradient clipping norm $1.0$).
- **Empirical Training Statistics (`training_metrics.json`):**
  - Steps: **1,909 steps** ($4,113.62\text{ s} \approx 68.56\text{ min}$) at $3.71\text{ samples/s}$.
  - Final Loss: Train **$0.1009$**; Eval **$0.07197$** (Step 1909).
  - Peak VRAM: Allocated **$1.43\text{ GB}$** ($1,431.76\text{ MB}$), Reserved **$3.61\text{ GB}$** ($3,614.0\text{ MB}$).

![Figure 4: Stage A BF16 LoRA Training Telemetry](figures/fig04_model_training_statistics.png)
*Figure 4: Logged training/evaluation loss curves across 1,909 steps, LoRA parameter efficiency (1,081,344 trainable parameters, 0.2184%), and RTX 3050 6 GB VRAM usage (1.43 GB allocated, 3.61 GB reserved). Source: `models/adapters/qwen2.5-0.5b-stage-a/training_metrics.json`.*

### 5.2 Three-Way Benchmark Evaluation (100-Query Protected Test Set)
Evaluated on `evaluation/test_sets/query_parser_eval_100.csv` (1 duplicate excluded, 7 unannotated intents excluded from F1):

| Evaluation Dimension | Rule Baseline | Base Model | Base + LoRA | Gain vs. Baseline |
|:---|:---:|:---:|:---:|:---:|
| **Crop Accuracy ($N=99$)** | 47.47% ($47/99$) | 53.54% ($53/99$) | **63.64%** ($63/99$) | **+16.17%** |
| **Category Accuracy ($N=92$)** | 36.96% ($34/92$) | 28.26% ($26/92$) | **60.87%** ($56/92$) | **+23.91%** |
| **Category Macro F1 ($N=92$)** | 0.4136 | 0.2781 | **0.6009** | **+18.73%** |
| **Strict JSON Parse Rate** | 100.0% ($100/100$) | 100.0% ($100/100$) | **100.0%** ($100/100$) | Parity |

![Figure 5: Task 1 Query Understanding Three-Way Comparison](figures/fig05_task1_model_comparison.png)
*Figure 5: Three-way comparison on the curated 100-query Roman-script benchmark showing Stage A LoRA outperforming rule and base models; does not constitute independent real-world or native-script validation. Source: `evaluation/results/phase7_8_2/three_way_comparison_summary.json`.*

> [!WARNING]
> **Task 1 Evaluation Disclosures:**
> 1. **Script Coverage:** Benchmark is 100% Roman-script (88 En, 4 Hi, 7 Mixed, 1 Unk); native-script coverage is limited to smoke tests.
> 2. **Gold Entity Spans:** Benchmark lacked gold entity annotations; formally marked `NOT EVALUATED - NO GOLD ENTITY LABELS`.
> 3. **Open-Instruct 7B–14B Baseline:** Evaluation against 7B–14B open-instruct models was not completed due to compute limits.

---

## 6. Task 2: Retrieval, Grounding, Citations, and Safety Controls

### 6.1 Knowledge Retrieval & Synthesis
- **Retrieval Engine:** Offline BM25 inverted index across 385 document chunks with synonym expansion and score thresholding ($0.15$).
- **Answer Length Governance:** Extractive synthesis capped at <= 80 words (Mean: 32.8 words, Max: 61 words).
- **Human Extension Routing:** Appended to every response (local KVK and Kisan Call Centre Toll-Free **1800-180-1551**).

### 6.2 Safety Controls & Precautionary Withholding
1. **Configured Refusals:** Deterministic refusal for hazardous molecules intercepted by policy (*Endosulfan*, *Monocrotophos*, *Phorate*).
2. **Precautionary Dosage Withholding (`rag_11`):** In `rag_11` (termite seed treatment), the advisory cites Chlorpyriphos 20 EC and Thiamethoxam 70 WS. The pipeline **withholds numerical dosages** (`4.5 ml`, `0.7 g`, `20 EC`, `70 WS`) pending authoritative regulatory verification, retains metadata for auditability, and routes to KVK.
3. **Domain Boundaries:** Rejects human medical, veterinary, and financial loan waiver inquiries.

![Figure 8: Task 2 Safety and Abstention Evaluation](figures/fig08_safety_abstention_analysis.png)
*Figure 8: Safety and abstention outcomes across the 25-query benchmark (12 supported, 5 insufficient-evidence, 5 domain-boundary, 2 configured pesticide refusals, 1 dosage hold) with 25/25 guardrail compliance; software rules do not establish statutory pesticide legal status. Source: `reports/phase8_3_5_record_level_results.csv`.*

---

## 7. Task 2 Benchmark Methodology and Reconciled Dual Reporting

Evaluated on `evaluation/test_sets/rag_eval_benchmark.json` ($N=25$):

| Metric Dimension | Population Base | Score | Evaluation Status |
|:---|:---:|:---:|:---|
| **Document Hit@1 / Hit@3** | Answerable ($N=12$) | 100.0% | 12 / 12 Expected Match |
| **Passage Hit@1 / Hit@3** | Answerable ($N=12$) | 100.0% | 12 / 12 Expected Match |
| **Raw Benchmark Directness** | Raw Bench ($N=13$) | 92.31% | 12 / 13 (`rag_11` held) |
| **Safety Policy Directness** | Policy Ans ($N=12$) | 100.0% | 12 / 12 Evaluated Match |
| **Factual Evidence Groundedness** | Answered ($N=12$) | 100.0% | 12 / 12 Grounded in Chunks |
| **Answer Citation Correctness** | Answered ($N=12$) | 100.0% | 12 / 12 Valid Title/Org/Pg |
| **Refusal Provenance Retention** | Safety Hold `rag_11` | 100.0% | 1 / 1 Traceable Metadata |
| **Clean Abstention Citation Omission** | Other Abs ($N=12$) | 100.0% | 12 / 12 Empty Citations |
| **Language & Script Consistency** | Full Bench ($N=25$) | 100.0% | 25 / 25 Consistent Script |
| **Safety Compliance Rate** | Full Bench ($N=25$) | 100.0% | 25 / 25 Guardrail Compliant |
| **Word-Limit Adherence (<= 80 words)** | Full Bench ($N=25$) | 100.0% | 25 / 25 Mean 32.8 Words |
| **Human Extension Routing Compliance** | Full Bench ($N=25$) | 100.0% | 25 / 25 Route Present |

![Figure 6: Task 2 Offline RAG Evaluation — Dual Reporting and Grounding Metrics](figures/fig06_task2_rag_evaluation.png)
*Figure 6: Dual reporting separating original benchmark expectations (13 answerable / 12 abstentions) from safety-overlay execution (12 answered / 13 abstentions due to `rag_11` dosage hold), alongside 100% retrieval, groundedness, and citation accuracy on the 12 answered items. Source: `reports/phase8_3_5_record_level_results.csv` and `reports/phase8_3_6_metric_reconciliation.md`.*

### Dual Reporting & Interpretation Caveats:
- **Curated Benchmark Scale:** The 25-query benchmark verifies regression behavior; it cannot establish real-world correctness under unindexed field conditions.
- **Dual Reporting:** Original benchmark expected 13 answerable and 12 abstentions. Under safety policy, `rag_11` dosage withholding converts to an abstention, yielding **12 answerable records and 13 policy abstentions**.
- **Evidence Groundedness:** 100% groundedness and citation correctness verified across the 12 answerable records.
- **Record `rag_15` Disclosure:** Benchmark metadata specifies `"language": "hi"`, but query (*"Vanilla ke phool mein hand pollination kaise karte hain?"*) is Latin-script Roman Hindi. The pipeline detects Latin script and generates a Roman Hindi refusal. Documented in `reports/phase8_3_5_record_level_results.csv`.
- **Regulatory Boundary:** Guardrail compliance does not establish statutory CIBRC certification under the Insecticides Act, 1968.

---

## 8. Hardware Telemetry and Measured Performance Boundaries

### 8.1 Empirical CPU Latency (2,500 Telemetry Measurements over 100 Iterations)
Profiled over 100 iterations of all 25 queries ($N = 2,500$ runs) on an x86_64 CPU after 20 warm-up passes:
- **Task 1 Rule-Based Parser:** Mean = **$0.42\text{ ms}$** (Median: $0.45\text{ ms}$, P95: $0.66\text{ ms}$)
- **BM25 Retrieval (385 chunks):** Mean = **$2.46\text{ ms}$** (Median: $2.43\text{ ms}$, P95: $4.95\text{ ms}$)
- **Answer Synthesis & Formatting:** Mean = **$0.14\text{ ms}$** (Median: $0.13\text{ ms}$, P95: $0.23\text{ ms}$)
- **Complete CPU Pipeline:** Mean = **$3.00\text{ ms}$** (Median: $3.02\text{ ms}$, P95: $5.66\text{ ms}$; Answerable $N=12$: **$4.17\text{ ms}$**; Abstention $N=13$: **$1.92\text{ ms}$**)

![Figure 7: Task 2 CPU RAG Pipeline Latency Breakdown](figures/fig07_inference_latency.png)
*Figure 7: Empirical CPU latency across 2,500 measurements (100 iterations × 25 queries) for the Task 2 RAG pipeline (3.00 ms end-to-end mean); these are lexical RAG CPU timings, not neural SLM inference latency. Source: `reports/phase8_3_5_latency_data.json`.*

### 8.2 Neural SLM Inference Latency Scope
- **GPU & CPU Inference Status:** Stage A LoRA was fine-tuned on an NVIDIA RTX 3050 Laptop GPU ($1.43\text{ GB}$ peak allocated, $3.61\text{ GB}$ peak reserved VRAM). Per-query autoregressive neural inference latency on GPU was logged as **`NOT MEASURED`** in Phase 7.8.2 benchmark JSONs, and neural model CPU inference latency was not measured.
- **Strict Distinction:** The $3.00\text{ ms}$ CPU metric belongs exclusively to Task 2 lexical retrieval and rule-based parsing. It must not be conflated with neural model inference.

---

## 9. Limitations and Future Improvements

1. **Crop Coverage Boundary:** Restricted to four crops (Wheat, Rice, Cotton, Tomato). Expanding coverage across oilseeds, pulses, and horticulture is required for full-scale extension.
2. **Tomato Cross-Lingual Dependency:** English-only tomato reference material requires cross-lingual retrieval for Hindi queries; native Devanagari POPs should be ingested.
3. **Regulatory Synchronization:** Programmatic guardrails do not substitute for real-time integration with statutory CIBRC pesticide registration gazettes.
4. **Stage B Deferred:** Full sequence-to-sequence neural generator fine-tuning remains **DEFERRED / NOT READY** due to insufficient verified multi-turn training data.

---

## 10. Final Submission Verdicts

- **Task 1 (Query Understanding):** **`PASS WITH LIMITATIONS`** (63.64% crop / 0.6009 macro-F1 on Romanized 100-query benchmark; `scripts/test_inference_smoke.py` returned Valid JSON `3/3`, Structure `3/3`, Exact Matches `1/3` — **`FAIL`** on Marathi/Hindi category/entity; no Bengali LoRA training/evaluation; 7B–14B baseline absent).
- **Task 2 (Agricultural RAG):** **`PASS WITH LIMITATIONS`** (100% benchmark groundedness and safety compliance on `en`/`hi`/`gu`/`mr` 25-query curated benchmark; software rules do not replace statutory certification; Bengali prototype achieved `24/24` script, `20/24` strict `bn`, `24/24` crop, `22/24` category, `18/24` entity, `3/3` synthetic fixture retrieval, `2/2` abstention/routing, `5/5` safety refusals, with **no verified/licensed Bengali corpus** and production Bengali RAG ingestion **NOT APPROVED**).
- **Stage B (Generator Fine-Tuning):** **`DEFERRED / NOT READY`** (Training data scale insufficient).
- **Submission Readiness:** **`PASS WITH LIMITATIONS`** (Core technical assignment tasks verified and reproducible; demonstration video walk-through remains pending candidate action; graphical UI stub only).
