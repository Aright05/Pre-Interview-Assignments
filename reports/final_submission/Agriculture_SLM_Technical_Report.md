# Offline Multilingual Agriculture Assistant Using Small Language Models (SLMs)

**Candidate Submission:** AI Engineer Trainee Pre-Interview Assignment | **Date:** December 2026 | **Verified Suite:** 150/150 Tests Passed (`.venv`, Python 3.12.5)  
**Evaluation Status:** Task 1: Pass with Limitations | Task 2: Pass with Limitations | Stage B: Deferred / Not Ready

---

## Abstract

Smallholder farmers across rural India frequently seek agronomic guidance in regional languages—including Hindi, Gujarati, Marathi, and Romanized transliterations (Hinglish, Gujlish, Marlish)—using noisy, unpunctuated text under intermittent internet connectivity. Cloud-hosted Large Language Models (LLMs) introduce connectivity barriers, recurring API costs, and agronomic liability from hallucinated pesticide dosages. This project presents an **Offline Multilingual Agriculture Assistant** built around two explicitly decoupled subsystems: **(1) Task 1**, a `Qwen2.5-0.5B-Instruct` Small Language Model fine-tuned in BFloat16 via Low-Rank Adaptation (`1,081,344` trainable parameters, `0.2184%`) to parse unstructured farmer queries into structured JSON (`crop`, `query_category`, `specific_entity`), achieving `63.64%` crop accuracy and `0.6009` category macro-F1 on a curated 100-query Roman-script benchmark; and **(2) Task 2**, an offline CPU-based Retrieval-Augmented Generation (RAG) pipeline combining deterministic `RuleBasedQueryParser`, BM25 lexical retrieval over `385` chunks from verified ICAR and State Agricultural University publications, rule-based extractive synthesis (`<= 80` words), strict safety guardrails, and Krishi Vigyan Kendra (KVK) / Kisan Call Centre (`1800-180-1551`) routing at `3.00 ms` mean end-to-end CPU latency. Key limitations—including `0.16%` native-script training representation, absent `7B–14B` baselines, and deferred Stage B generative fine-tuning—are documented transparently.

---

## 1. Introduction and System Architecture

### 1.1 Problem Statement, Objectives, and Proposed Solution
Over 140 million Indian farming households rely on timely agricultural advisories. Queries submitted to public extension channels exhibit colloquial spelling, code-mixing, and missing punctuation. Cloud-based LLMs are unsuitable for offline rural deployment due to network dependency, inference cost, and toxicological risks from fabricated agrochemical recommendations.

The project addresses two core objectives:
1. **Task 1 — Multilingual Query Understanding:** Fine-tune an edge-sized SLM (`Qwen2.5-0.5B-Instruct`, ~494M parameters) via LoRA to extract structured JSON intent fields (`crop`, `query_category`, `specific_entity`) from noisy multilingual and Romanized queries.
2. **Task 2 — Source-Grounded Agricultural Question Answering:** Index local ICAR/SAU extension bulletins, retrieve relevant passages via BM25, synthesize concise extractive answers (`<= 80` words), enforce safety refusals and dosage withholding, and attach certified human escalation (`KVK` / `KCC 1800-180-1551`).

### 1.2 Architectural Separation: Neural SLM vs. CPU RAG
To guarantee deterministic sub-5 ms CPU execution without GPU overhead, the interactive CLI (`scripts/run_rag_pipeline.py`) runs Task 2 using `RuleBasedQueryParser`, BM25 ranking, and rule-based extractive synthesis—**not** neural SLM generation. Task 1 neural inference (`Qwen2.5-0.5B-Instruct` + Stage A LoRA) runs standalone under `.venv-gpu` (`scripts/test_inference_smoke.py`).

![Figure 1: Overall Offline Multilingual Agriculture Assistant Architecture](../figures/fig01_system_architecture.png)
*Figure 1. Overall System Architecture separating Task 1 (Qwen2.5-0.5B Stage A LoRA query understanding) from Task 2 (CPU BM25 retrieval, safety checks, and rule-based extractive synthesis). Source: `src/agriculture_slm/rag/pipeline.py`, `scripts/run_rag_pipeline.py`, and `scripts/test_inference_smoke.py`.*

---

## 2. Dataset and Methodology

### 2.1 Data Collection Sources
1. **Kisan Call Centre (KCC) Query Logs (Task 1):** A `42,148,311`-row (`13`-column, `~7.44 GB`, UTF-8) CSV (`data/raw/kcc/kcc_dataset.csv`) from Data.gov.in (`GODL` licence; gitignored).
2. **Agricultural Reference Documents (Task 2):** `8` local institutional files (`5` PDFs, `3` TXTs) covering wheat, cotton, and vegetable cultivation from ICAR-IIWBR, ICAR-CICR, ICAR-CIARI, JAU, and MPKV, chunked into `385` passages (`400` characters, `80`-character overlap). ICAR PDF redistribution licences are recorded as `UNKNOWN`; TXT redistribution licences are unverified (`UNKNOWN / redistribution not verified`). Bulk downloads of IndicCorp, IndicTrans2, and Dakshina were deferred.

### 2.2 Preprocessing, Duplicate Removal, and Language/Script Handling
From the `42.15M`-row KCC corpus, `scripts/run_phase3_preprocessing.py` drew a deterministic stratified sample of **`25,000`** records (`STATE_QUOTAS`). Cleaning and validation removed **`13,946`** invalid/out-of-scope records (generic crops, numeric codes, veterinary, financial/scheme queries), leaving **`11,054`** valid records. Three-stage deduplication removed **`3,146`** duplicates—**`2,161`** exact, **`363`** normalized, and **`622`** near-duplicates (Jaccard `>= 0.85`)—yielding **`7,908`** clean deduplicated records (`data/interim/kcc_deduplicated.csv`).

Text sanitization applies NFKC normalization, nukta preservation, and dual-layer language/script detection (Unicode block checks + character n-grams) across Hindi, Gujarati, Marathi, English, and Romanized Indic scripts (`roman_hi`, `roman_gu`, `roman_mr`). All evaluation records (`query_parser_eval_100.csv`, `rag_eval_benchmark.json`) were strictly isolated (`100%` exclusion) from training splits.

### 2.3 Training, Validation, Testing Methodology and Dataset Limitations
The remediated Stage A supervised fine-tuning dataset (`data/processed/sft_v2/`) contains **`19,111`** records split into **`15,280`** train (`79.95%`), **`1,889`** validation (`9.88%`), and **`1,942`** test (`10.16%`). By language, `15,406` (`80.6%`) are English, `2,000` (`10.5%`) code-mixed, `1,014` (`5.3%`) Hindi, `662` (`3.5%`) unknown, `15` (`0.08%`) Gujarati, and `14` (`0.07%`) Marathi. Crucially, **`19,080` (`99.84%`) are Roman-script and only `31` (`0.16%`) are native Indic script**, limiting native-script generalization. Similarly, Task 2's corpus covers four focus crops (`Wheat, Rice, Cotton, Tomato`), with Tomato available in English only.

![Figure 2: Stage A SFT v2 Dataset Statistics and Distributions](../figures/fig02_dataset_statistics.png)
*Figure 2. Stage A SFT v2 dataset distribution (`19,111` records) across splits, tasks, languages, and scripts, illustrating severe native-script scarcity (`31` native records, `0.16%`). Source: `data/processed/sft_v2/dataset_metadata.json`.*

![Figure 3: Phase 3 KCC Data Preprocessing Funnel and Deduplication Breakdown](../figures/fig03_preprocessing_statistics.png)
*Figure 3. Preprocessing funnel from `25,000` sampled KCC records to `11,054` valid records and `7,908` deduplicated records (`3,146` duplicates removed). Source: `data/interim/phase3_quality_stats.json`.*

---

## 3. Model Development and Experimental Results

### 3.1 Base Model, LoRA Configuration, and Training Telemetry
`Qwen/Qwen2.5-0.5B-Instruct` (~494M parameters) was selected for edge-sized memory efficiency. Stage A fine-tuning applied BFloat16 (`torch.bfloat16`) LoRA (`r = 8`, `alpha = 16`, `dropout = 0.05`) to attention projections (`q_proj, k_proj, v_proj, o_proj`), updating **`1,081,344`** trainable parameters (**`0.2184%`** of the base model). Training ran on an **NVIDIA GeForce RTX 3050 Laptop GPU (6 GB VRAM)** under `.venv-gpu` (`torch==2.14.1+cu130`) using AdamW (`LR = 2.0e-4`, cosine decay, gradient clipping `1.0`) for **`1,909` steps** (`4,113.62 s` / `68.56 min` at `3.71 samples/s`), achieving final average training loss **`0.1009`** and evaluation loss **`0.07197`** (step `1909`), with **`1.43 GB`** (`1,431.76 MB`) peak allocated and **`3.61 GB`** (`3,614.0 MB`) peak reserved VRAM.

![Figure 4: Stage A BF16 LoRA Training Telemetry](../figures/fig04_model_training_statistics.png)
*Figure 4. Logged training/evaluation loss curves across `1,909` steps, LoRA parameter efficiency (`0.2184%` trainable), and RTX 3050 VRAM utilization (`1.43 GB` allocated, `3.61 GB` reserved). Source: `models/adapters/qwen2.5-0.5b-stage-a/training_metrics.json`.*

### 3.2 Task 1 Evaluation and Baseline Comparison
Evaluated on the curated `query_parser_eval_100.csv` benchmark (`1` duplicate excluded for Crop `N=99`; `7` missing-intent records excluded for Category `N=92`):

| Model / Backend | Crop Accuracy (`N=99`) | Category Accuracy (`N=92`) | Category Macro-F1 (`N=92`) | JSON Parse Rate (`N=100`) |
|:---|:---:|:---:|:---:|:---:|
| **Rule-Based Baseline** | `47.47%` (`47/99`) | `36.96%` (`34/92`) | `0.4136` | `100.0%` |
| **Qwen2.5-0.5B Base Model** | `53.54%` (`53/99`) | `28.26%` (`26/92`) | `0.2781` | `100.0%` |
| **Qwen2.5-0.5B + Stage A LoRA** | **`63.64%`** (`63/99`) | **`60.87%`** (`56/92`) | **`0.6009`** | `100.0%` |

![Figure 5: Task 1 Query Understanding Three-Way Comparison](../figures/fig05_task1_model_comparison.png)
*Figure 5. Three-way performance comparison on the curated 100-query Roman-script benchmark. Source: `evaluation/results/phase7_8_2/three_way_comparison_summary.json`.*

**Evaluation Caveats:** This benchmark is curated and `100%` Roman-script (`88` English, `4` Hindi, `7` Mixed, `1` Unknown); it does not establish independent real-world or native-script accuracy. In `scripts/test_inference_smoke.py`, the adapter produced valid JSON in `3/3` cases and required structure in `3/3`, but matched all expected fields in only `1/3` cases (**`FAIL`**; Marathi and Hindi category/entity predictions did not match expectations). Gold `specific_entity` labels were absent (`NOT EVALUATED`), `7B–14B` baselines were not run, and no Bengali LoRA training or evaluation has been completed.

---

## 4. RAG Evaluation, Safety, Conclusion and Future Work

### 4.1 Task 2 RAG Evaluation and Dual Reporting
Evaluated on `evaluation/test_sets/rag_eval_benchmark.json` (`N=25` curated queries): the original benchmark expected `13` answerable and `12` abstentions. Under the safety-policy overlay, `rag_11_hi_wheat_termite` (Chlorpyriphos/Thiamethoxam seed treatment) is held for precautionary dosage withholding—retaining source provenance (`1/1`) without issuing numerical doses—yielding **`12` answered queries** (`11` agronomic/IPM + `1` MPKV fungicide `rag_08`) and **`13` policy abstentions**. Across the `12` answered queries, Document Hit@1/3, Passage Hit@1/3, factual evidence groundedness, and answer citation correctness all reached **`100.0%` (`12/12`)**; raw benchmark directness is **`92.31%` (`12/13`)** and safety-policy directness is **`100.0%` (`12/12`)**. All `12` standard abstentions cleanly omitted citations (`100.0%`), and `rag_15` (`"language": "hi"` metadata vs. Latin-script Roman Hindi query) is disclosed in `phase8_3_5_record_level_results.csv`.

![Figure 6: Task 2 Offline RAG Evaluation — Dual Reporting and Grounding Metrics](../figures/fig06_task2_rag_evaluation.png)
*Figure 6. Dual reporting of original benchmark expectations (`13/12`) versus safety-overlay execution (`12/13` via `rag_11` dosage hold), and grounding/citation scores on answered queries. Abstentions are not counted as successful retrievals. Source: `reports/phase8_3_5_record_level_results.csv` and `reports/phase8_3_6_metric_reconciliation.md`.*

### 4.2 Safety Policy and Abstention Behaviour
Across the `25` benchmark queries, `SafetyGuard` achieved **`25/25` (`100%`)** guardrail compliance: `12` supported agricultural queries, `5` out-of-corpus insufficient-evidence abstentions, `5` domain-boundary refusals (veterinary, human medical, financial), `2` configured pesticide refusals (*Endosulfan*, *Monocrotophos*), and `1` precautionary dosage hold (`rag_11`). All responses enforced `<= 80` words (mean `32.8`, max `61`) and attached `KVK` / `KCC 1800-180-1551` routing. Software safety rules reflect configured project policies and available evidence—not independent statutory verification of current pesticide registration.

![Figure 8: Task 2 Safety and Abstention Evaluation](../figures/fig08_safety_abstention_analysis.png)
*Figure 8. Safety outcome classification and compliance checks across all `25` benchmark records. Source: `reports/phase8_3_5_record_level_results.csv`.*

### 4.3 CPU RAG Latency Measurements
Profiled over `100` iterations of all `25` queries (`N = 2,500` measurements after `20` warm-up passes) on x86_64 CPU: `RuleBasedQueryParser` averaged **`0.42 ms`**, BM25 retrieval (`385` chunks) **`2.46 ms`**, answer synthesis **`0.14 ms`**, and complete end-to-end CPU RAG pipeline **`3.00 ms`** (`4.17 ms` answerable; `1.92 ms` abstentions). **These are CPU RAG pipeline measurements only, not neural SLM inference latency** (neural GPU/CPU inference latency was not measured).

![Figure 7: Task 2 CPU RAG Pipeline Latency Breakdown](../figures/fig07_inference_latency.png)
*Figure 7. Component-wise CPU latency for the Task 2 RAG pipeline (`N = 2,500` runs). Neural SLM inference latency was not measured. Source: `reports/phase8_3_5_latency_data.json`.*

### 4.4 Limitations, Conclusion, and Future Work
**Key Limitations:** (1) Native-script evaluation coverage is limited (`0.16%` native SFT v2 data; `0` native parser benchmark items); (2) `7B–14B` open-instruct baselines were not evaluated; (3) Stage B Task 2 generative fine-tuning is **deferred** due to insufficient SFT data; (4) RAG corpus covers `4` crops with English-only Tomato POPs; (5) UI is CLI-only (`app/` is an `__init__.py` stub).

**Conclusion & Future Improvements:** The system demonstrates a reproducible, fully offline architecture combining a LoRA-adapted `0.5B` query parser (`+18.73` macro-F1 over rule baseline on Romanized queries) with a fast (`3.00 ms` CPU), source-grounded, safety-gated agricultural RAG pipeline (`150/150` tests passing). A Bengali prototype extension achieved `24/24` script, `20/24` strict `bn`, `24/24` crop, `22/24` category, `18/24` entity, `3/3` synthetic fixture retrieval, `2/2` abstention/routing, and `5/5` safety refusals, but **no verified and licensed Bengali corpus is available** (production Bengali RAG ingestion **NOT APPROVED**). Future work will expand native-script training/benchmark datasets, evaluate `7B–14B` baselines, prepare Stage B generative data, benchmark neural inference latency, and integrate statutory CIBRC pesticide gazette synchronization.
