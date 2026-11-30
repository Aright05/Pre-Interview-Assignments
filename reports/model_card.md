# Model Card: Qwen2.5-0.5B-Instruct-Agriculture-Stage-A

**Model Identifier:** `Qwen2.5-0.5B-Instruct-Agriculture-Stage-A`  
**Base Model:** `Qwen/Qwen2.5-0.5B-Instruct` (494M parameters, Alibaba Cloud)  
**Adapter Type:** Parameter-Efficient Fine-Tuning (PEFT) via LoRA  
**Artifact Directory:** `models/adapters/qwen2.5-0.5b-stage-a/`  
**Domain & Task:** Task 1: Multilingual Farmer Query Understanding (JSON Intent Extraction)  
**Release Status:** **Research Prototype (Pre-Interview Assignment Submission)**  

---

## 1. Intended Use & Integration Boundary

- **Primary Use:** Extracts structured JSON schemas (`crop`, `query_category`, `specific_entity`) from noisy, unpunctuated multilingual farmer inquiries in **Hindi**, **Gujarati**, **Marathi**, and **transliterated Roman Indic scripts (Hinglish, Gujlish, Marlish)**.
- **Architectural Integration Boundary:** This model card documents the fine-tuned Stage A LoRA adapter developed and evaluated for Task 1. The interactive CLI demo (`scripts/run_rag_pipeline.py`) currently runs via the deterministic `RuleBasedQueryParser` for sub-$5\text{ ms}$ CPU performance. Direct neural adapter coupling into Task 2 RAG remains an architectural pathway.
- **Deployment Scope:** Edge devices, local kiosks, or rural advisory servers without continuous internet access once weights are stored locally.

---

## 2. Out-of-Scope & Prohibited Applications

- **Direct Chemical Prescriptions:** The model extracts entities only; it does **not** validate chemical safety or generate dosage prescriptions.
- **Medical & Veterinary Inquiries:** Prohibited from diagnosing human medical symptoms or livestock veterinary conditions.
- **Financial & Legal Advice:** Prohibited from interpreting loan waiver policies, subsidies, or land tenure laws.
- **Regulatory Status:** This research prototype is **not** a certified agricultural advisory authority under the Ministry of Agriculture & Farmers Welfare or CIBRC.

---

## 3. Training Data & Leakage Isolation

- **Corpus Origin:** Kisan Call Center (KCC) farmer query logs across northern and western India, augmented with synthetic native Devanagari and Gujarati queries to balance Roman-script dominance.
- **Sanitization & Split:** Cleaned via NFKC Unicode normalization, whitespace trimming, and string/Jaccard deduplication.
- **Benchmark Isolation:** 100% strict exclusion of all evaluation records (`query_parser_eval_100.csv` and `rag_eval_benchmark.json`) from training sets.

---

## 4. Training Hyperparameters & Empirical Metrics

- **Precision & Target Modules:** BFloat16 (`torch.bfloat16`) on attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`).
- **LoRA Configuration:** Rank $r = 8$, Scaling $\alpha = 16$, Dropout $= 0.05$.
- **Trainable Parameters:** **1,081,344** (**0.2184%** of 494M base parameters).
- **Optimization:** AdamW ($\text{LR} = 2.0 \times 10^{-4}$, Cosine decay, Gradient clipping norm $1.0$).
- **Logged Empirical Metrics (`training_metrics.json`):**
  - Steps: **1,909 steps** ($4,113.62\text{ s} \approx 68.56\text{ min}$) at $3.71\text{ samples/s}$.
  - Final Loss: **$0.1009$**.
  - Peak VRAM (GPU Training): Allocated **$1.43\text{ GB}$** ($1,431.76\text{ MB}$), Reserved **$3.61\text{ GB}$** ($3,614.0\text{ MB}$).

---

## 5. Evaluation Summary (100-Query Protected Benchmark)

Evaluated on `evaluation/test_sets/query_parser_eval_100.csv` with strict format validation:

| Metric | Rule Baseline | Qwen2.5-0.5B Base | Qwen2.5-0.5B + LoRA | Absolute Gain vs. Baseline |
|:---|:---:|:---:|:---:|:---:|
| **Crop Accuracy ($N=99$)** | 47.47% | 53.54% | **63.64%** ($63/99$) | **+16.17%** |
| **Category Accuracy ($N=92$)** | 36.96% | 28.26% | **60.87%** ($56/92$) | **+23.91%** |
| **Category Macro F1 ($N=92$)** | 0.4136 | 0.2781 | **0.6009** | **+18.73%** |
| **JSON Parse Success Rate** | 100.0% | 100.0% | **100.0%** ($100/100$) | Parity |

---

## 6. Known Limitations & Evaluation Disclosures

1. **Benchmark Script Bias:** The 100-query benchmark is 100% Roman-script (88 English, 4 Hindi, 7 Mixed, 1 Unknown). While native Devanagari and Gujarati smoke tests pass, comprehensive native-script benchmark evaluation remains an area for future work.
2. **Entity Evaluation:** Gold entity annotations were not provided in the benchmark CSV and were formally marked `NOT EVALUATED - NO GOLD ENTITY LABELS`.
3. **Inference Latency:** Per-query neural autoregressive inference latency was logged as `NOT MEASURED` in benchmark JSONs.

---

## 7. Safety & Human Escalation

- **Downstream Interception:** Extraction outputs feed into downstream safety guards that reject configured hazardous substances (*Endosulfan*, *Monocrotophos*, *Phorate*) and enforce precautionary dosage withholding (*Chlorpyriphos*, *Thiamethoxam*).
- **Human Escalation:** Downstream routing provides certified public extension access:
  - **Local Extension:** Nearest district **Krishi Vigyan Kendra (KVK)** or State Agricultural University.
  - **National Helpline:** **Kisan Call Centre (KCC)** Toll-Free: **`1800-180-1551`**.
